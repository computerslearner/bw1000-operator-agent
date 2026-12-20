# MatMul

## BW1000 纯 TileLang MMAC 硬件驱动优化手册

在 BW1000（`gfx936`：80 CU、Wave64、64 KiB LDS/块、**无独立 AGPR**、`v_mmac_f32_16x16x16_f16` 累加占用 VGPR，**128 VGPR 为驻留悬崖**：`<=128` 时 8 waves/CU，`>128` 跌至 4 waves/CU）上，FP16 输入 / FP32 累加 / FP16 输出的 TileLang GEMM 必须包含 `_GFX936_FP16_MMAC` 兼容宏。周一实测参考：
- **`1024³` 分块反转**：`MMAC64`（256 块，3.2 块/CU）wall **`44.86 µs`** 快于 `MMAC128`（仅 64 块，填不满 80 CU）**`51.16 µs`**，同卡 `torch.mm` 为 `16.47 µs`；
- **`2048³` 大方阵**：`MMAC128`（256 块填满 80 CU 且数据复用高）wall **`183.82 µs`** 快于 `MMAC64` **`234.96 µs`**，同卡 `torch.mm` 为 `58.30 µs`；
- **`MMAC128 2048³` PMC 病灶**：`VGPR=136`（刚好越过 128 红线仅 4w/CU）、`SGPR=32`、`LDS=16 KiB`、`scratch=0`，**`L1 stall = 14.52%`**、**`LDS bank conflict = 8.57%`**（`L2 命中 = 90.74%`）。

| 优化方向（纯 TileLang） | 适用形状特征 | 触发硬件信号 | 纯 TileLang 实现思路（原则） | 预期指标变化与避坑 | 停止 / 回退条件 |
|---|---|---|---|---|---|
| **1. 算法更换：纯 TileLang 2-Stage Split-K** | 严重欠填充的窄/小输出深 K 矩阵：`ceildiv(M,64)*ceildiv(N,64) < 40` 且 `K >= 512`（如 `S2_narrow 64×1024×512` 仅 8 块占 10% CU） | `grid_blocks << 80 CU`（缩小 Tile 仍填不满 80 CU），且 `K` 维循环迭代深 | 写两个纯 TileLang `@T.prim_func`：① `gemm_splitk` 使用 3D 网格 `(ceildiv(n,BN), ceildiv(m,BM), split_k)`，每段沿 `K` 切块用 `T.gemm` 做 FP32 累加，把局部和写入 FP32 临时张量 `partial[sk, gm, gn]`；② `reduce_splitk` 沿 `split_k` 归约后转 FP16 写回 `C[m, n]`。选 `split_k` 使总块数落在 `80–240` 之间且每段 `k_chunk >= 4 * tile_k` | 总块数从个位数拉满至 >= 80 CU，显著压低欠填充耗时；**务必用 FP32 存局部和**保证精度与抵消正确性，避免跨 CU 原子/内存一致性坑 | 若 `K` 太短或 `split_k` 过大导致 Stage 2 写读与二次发射反噬完整调用，调小 `split_k` 或回退单核 |
| **2. 输出 Tile / `tile_k` / `threads` 与 `WarpPolicy` 匹配** | 轻度欠填充、尾波空转（wave quantization）或 VGPR 卡在 `>128` 悬崖（如 `1024³`、`M2_wide`、`M3_tall`、`L1_sq`、`L2_wide`） | ① `grid < 80` 或 `grid` 略超 80 倍数形成尾波空转；<br>② `VGPR > 128` 导致 `max_blocks_per_cu == 1` | 按 `(M, N)` 比例选用匹配 Tile（`64×64`、`64×128`、`128×64`、`128×128`），搭配 `tile_k=16/32`、`threads=128/256` 及 `policy=T.GemmWarpPolicy.Square/FullRow/FullCol`：目标是**填满 80 CU、降低尾波浪费、同时尽量将 `VGPR` 压回 `<= 128`（双倍驻留至 8 waves/CU）** | 宽投影（如 `128×3584×18944`）上 `64×128×16` + `128T` 可将 VGPR 压至 ~62–116 并显著提速；非对称长宽矩阵用对应非对称 Tile 提高 L2 复用 | 若扩大 Tile 致 `VGPR > 192` / `scratch > 0` 或缩小 Tile 致算术强度暴跌，立即回退 |
| **3. L2 CTA 光栅重排（`T.use_swizzle`）+ LDS Swizzle 消冲突** | 大中矩阵：`LDS_bank_conflict_pct >= 5%`、`L1_stall >= 10%` 或 `L2_read_amplification` 偏高（如 `1024³`、`2048³`、`L4_large_rect`） | `LDS BC >= 5%`、`L1_stall >= 10%` 或 `L2_read_amp` 偏高 | ① 在 `with T.Kernel(...)` 内加 `T.use_swizzle(panel_size=4)` 或 `panel_size=8`（参考 Triton/TileLang 官方 grouped ordering），按面板重排 Block 发射顺序提升 A/B 的 L2 命中与复用；<br>② 对 `left`/`right` 共享内存显式 `T.annotate_layout({left: tilelang.layout.make_swizzled_layout(left), right: tilelang.layout.make_swizzled_layout(right)})` 消除 32-bank LDS 冲突 | `LDS_bank_conflict_pct` 明显下降、`L2_hit_pct` 上升、`L2_read_amp` 下降；单因素修改便于验证真实因果 | 若 `bank conflict` 未降或 `panel_size` 过大引发负效应，调整 `panel_size`（4/8/16）或回退 |
| **4. 谨慎软件流水（`T.Pipelined`）与 Shared Epilogue 向量写回** | 仅当 `LDS * 2 <= 32 KiB` 且 `VGPR` 有充足余量时，或 ISA 显示 C 写回全为 16-bit 标量存储时 | `L1_stall` 高且当前 LDS <= 16 KiB、VGPR <= 96；或 `global_store` 宽指令占比 = `0%` | ① **仅在资源充裕的 Tile（如 `64×64×16`、`64×128×16`）尝试 `for bk in T.Pipelined(k_tiles, num_stages=2):`**；<br>② 尝试通过 `C_shared = T.alloc_shared((tile_m, tile_n), "float16")` 先 `T.copy(acc, C_shared)` 再 `T.copy(C_shared, C[...])` 合并写回带宽（核查总 LDS 不超过驻留门槛） | 掩盖访存延迟或提升写回指令宽度；每次必须核对 `VGPR`、`LDS`、`scratch` 与 `compiled_hip_audit` | **双缓冲硬反例**：在 `128×128×32` 上开 `num_stages=2` 会使 LDS `16→32 KiB` 驻留减半，实测 `2048³` 退化至 **`0.569×`**；`num_stages=3` 极易触发 `scratch > 0`。一旦溢出或退化立刻回退 |
| **5. 非整除 `K` 快主循环 + 单尾块保护** | `K % tile_k != 0` 的形状（如 `M4_oddK 512×1040×512`、`K270/K530/K1040`） | 父版 `gemm_tail` 把全部 `K` 迭代都放入带 `T.if_then_else` 的逐元素标量拷贝，导致耗时暴涨 | 当 `M % tile_m == 0` 且 `N % tile_n == 0` 但 `K % tile_k != 0` 时，将 `K` 拆分为**前 `k // tile_k` 轮走无分支快路径 `T.copy` + `T.gemm`**，仅最后 1 块 `rem_k` 用带 `gk < k` 补零保护的尾块循环完成累加 | 主循环恢复宽加载与 Swizzle，奇 `K` 形状大幅提速，同时全量通过 `K=270/530/1040` 精度门禁 | 若遗漏最后 1 个尾块补零导致数值超 `atol=rtol=5e-3`，或 `v_mmac` 计数归零，立即修复 |

**TileLang-Hygon 0.1.12 实证反例与编写红线**：
1. **双缓冲 LDS 驻留反证（必读）**：在 `128×128×32` 上直接开 `T.Pipelined(num_stages=2)` 会把单块 LDS 从 `16 KiB` 翻倍至 `32 KiB`，每 CU 最大驻留块数从 `4` 砍半为 `2`，实测 `2048³` 退化至 **`0.569×`**（`325.10 µs vs 185.15 µs`）；`num_stages=3` 在 `64×128×16` 上也退化至 `0.566×`。开流水线前务必先用资源估算器核算 `LDS × num_stages` 与 `VGPR` 驻留台阶！
2. **必须保留 `v_mmac`**：每份候选都必须在 `with T.Kernel(...)` 内 `T.import_source(_GFX936_FP16_MMAC)` 并核查 `compiled_hip_audit` 中 `mmac_call_count > 0`，防止 TileLang 静默退回标量 FMA。
3. **单形状分界稳定原则**：`128×64×32` 等非对称分块在 `1024³` 可胜出，但直接套到 `2048³` 会退化至 `0.537×`；针对当前目标形状做单因素深度优化时，只关注当前形状的硬件病灶，但仍须通过全部通用边界（含 `K % 32 != 0` 与生命周期）正确性检查，严禁硬编码测试维度常数或调用 `torch.mm` / 内联 C++ 内核。

---

从 (M,K,N)、转置/连续布局、输入与累加 dtype 判定合法路径。估算 2MKN FLOP 及最低逻辑字节，用同卡同精度的成熟 GEMM 做参照。M 小时先检查权重读取、输入转换和启动；M 增大且存在跨输出复用时，可检验共享分块、线程内小块及加载映射。明确线程块、输出 tile 与 K tile，三者用途不同。

先核对编译后实际指令、边界填零、同步和资源变化，再评价加大 tile、流水线或目标矩阵指令。矩阵指令可编译仍需全形状数值通过。共享分块胜过标量父版后继续报告相对库的结果。预转换或重排权重须写清动态权重、准备耗时、复用次数、驻留空间与失效语义。

固定 A/B 布局、FP32 累加与输出舍入，分别取小 M 解码和较大 M 预填充。同瓦片顺序先比较同步装载与只预取下一 K 块，再比较双缓冲；尾 K 补零，所有线程一致到达屏障。核对共享内存字节、生成的加载/矩阵指令和有效网格。只有权重确实可复用时才能摊销预排布；动态权重的转换、分配计入完整调用。若短 K 没有足够阶段重叠或 LDS 压力抵消收益，优先比较通过当前契约的成熟库。

对连续 A[M,K]、B[K,N]，先核对工程入口的参数顺序 (M,N,K)。单行解码可让相邻线程读取 B 的相邻列，多个线程组分担同一输出列的 K，块内合并 FP32 部分和后再舍入。检查 K 分组与列块的整除条件，并用仅最后一个 K 非零、正负抵消和错位连续输入检验尾项、加法顺序与对齐。多行预填充可让每块计算多行多列以复用两侧输入。固定输出分块，分别计算小投影与宽投影的实际块数；分块加大后，小投影可能因网格过小而退化。

尝试 T.gemm 前，按本机目标架构、输入精度和编译参数先编译一个最小合法 tile，检查编译器是否支持生成的矩阵 intrinsic，再扩到整组形状。显式 plan 可能覆盖 build 的默认线程数；以设备包核对实际 block、grid 和改变的形状。对限定形状的提案，在源码分派处列明条件，逐个对照其余已登记形状的编译图。用同卡 FP16 torch.mm 做含输出分配的完整调用对照，两臂先经过同一 FP32 参考和数值用例。分别报告相对自研父版和相对库的逐形状结果。

在 gfx936 上，若 TileLang 生成的 FP16 16×16×16 矩阵内建函数报未声明，核对本机 DTK 的 BuiltinsAMDGPU.def。已验证的一组名字是 TileLang 的 __builtin_hcu_mmac_f32_16x16x16_f16 与 DTK 的 __builtin_amdgcn_mmac_f32_16x16x16f16。先对两个名字分别编译同一个 half4 × half4、float4 累加的最小样例，检查汇编中的 v_mmac_f32_16x16x16_f16。若启用兼容定义，把它限定在候选设备源码、gfx936、原名字缺失且替代名字可用的条件下。还要反汇编实际加载的设备包，核对操作数布局、错位连续视图及 FP32 参考舍入。比较同步与两级 K 循环时固定输出 tile、K 深度、线程数和指令类型，记录两档实际动态共享内存、网格和完整调用。短 K 与长 K 分开定夺。

在 gfx936、FP16/FP32 累加的宽投影 M=128、N=18944、K=3584 上，固定 128 线程与 K tile=32，64×64 MMAC 父版约 335 µs；单独缩 N 到 32 或缩 M 到 32 的筛选各约 440 与 654 µs。同卡 torch.mm 约 112 µs。优先保留已证实的 64×64 形状分派；继续缩 tile 要指出新的资源证据并独立测试。证据见 results/engineering/operator_skills/matmul03/parent-n32/result.json 与 parent-m32/result.json。

固定 64×64×32 后，单改右矩阵 LDS 排列的同卡筛选与两次确认为约 334 对 293 µs。复用时核查 B 的布局标注、实际 LDS 读取以及宽投影分派，并重测 D05、M=129 与 torch.mm。记录见 results/engineering/operator_skills/matmul03/layout-rebind/delivery-check/result.json。


在 gfx936 FP16 输入、FP32 累加的 128×18944×3584（M,N,K），双侧 LDS 布局、64×64 输出块、128 线程固定时，K tile 从 32 到 16，动态 LDS 从 8192 B 降为 4096 B，VGPR 从 86 降为 62；新编译完整调用约 244 µs，torch.mm 约 110 µs。K=64 仅约 0.47×。M=129 原标量回退约 4.2 ms。使用三块行方向网格、A 尾行补零和 C 有界写出的 MMAC 分派后，约 376–378 µs，库约 130–132 µs。仅在这两个已确认形状采用。M=127、130 等仍是独立研究目标。可分别测完整块与尾块的双启动成本。 实测依据见 results/engineering/operator_skills/depth01/result.json。


继续在 M=127、129、130，N=18944、K=3584 上直接比较。M=127 和 130 的单核行尾保护路径分别通过三次重新编译版配对，约 269 与 380 µs，M=128、129 回退复核通过。整块与尾块拆成两次启动时，对单核的完整调用速度比为 0.69–0.90；复用同一设备码、预准备两个启动句柄，双启动对单核的比值仍约 0.70–0.90。将相同设备码按主机启动方式交叉对照，再决定是否改变分派。工程证据见 results/engineering/operator_skills/depth02/result.json。


M=130、N=18944、K=3584 的受保护行尾路径中，固定 64 输出行、128 线程和 K tile=16。将每块输出列从 64 扩到 128，三轮新编译版完整调用约 284–285 µs，父版约 366 µs，torch.mm 约 117 µs。grid 从 (296,3,1) 变为 (148,3,1)，VGPR 从 64 增至 116。256 列使用 217 VGPR，虽快过父版，三轮筛选仍慢于 128 列。只在 M=130 启用该分派。证据见 results/engineering/operator_skills/depth03/result.json。

对 M=130、N=18944、K=3584 的 FP16 宽投影，固定 64×128×16 分块时，128、256、512 线程的每线程 VGPR 分别为 116、63、39，动态 LDS 都是 6144 B。三进程完整调用分别约 283–285、330–331、550 µs。保留 128 线程分派。更多线程降低了每线程寄存器数，但本次实测耗时增加。新的提案应明确改变哪一段 A/B 搬运或哪部分行尾计算；库实现的线程数只有在对应输出块和数据布局下才有可比性。证据见 results/engineering/operator_skills/depth04/result.json。

在 gfx936 的 FP16 宽投影（N=18944，K=3584），M=128、129、130 使用同一份 64×128×16 源码和 128 线程时，从 128 到 129 行完整调用约由 228 µs 变为 285 µs。使用同一 M=130 二进制和相同的 130 行输出分配，仅将活动行块数由 2 增至 3，三次观察均增加约 61 µs。统一分派在 M=128、129 相对旧父版通过重编译后三轮确认，速度比分别约 1.065×、1.27×。M=130 单独改用 32×128 行列分块降至约 0.63×。处理行尾时比较有效行占比、行方向网格和权重搬运次数，并同时检查整齐 M=128 的库差距；在本轮边界对照中整齐形状同卡 torch.mm 约 110 µs。证据见 results/engineering/operator_skills/depth05/result.json。

M=128、N=18944、K=3584、64×128×16 和 128 线程的完整调用对照中，带行保护的两级 K 流水仅有 1.011–1.013×，三级约 0.566×。两级动态 LDS 从 6144 B 增至 12288 B，三级增至 18432 B。对齐 A 的整块复制在串行循环生成与父版相同的设备图，配两级流水却约 0.82×。交换 grid 轴、扩大 M tile 以及分摊累加器也未达到 3% 门槛。判断流水效果应检查生成设备图和同卡配对。相邻 M=127 经单独筛选和重编译，64×128×16 版本从 260.49–260.79 µs 降到 223.83–223.94 µs；当前在 M=127、128、129、130 使用已验证的 128 列输出分块。证据见 results/engineering/operator_skills/depth06/result.json。


宽投影和小尾矩阵都应直接与 FP16 torch.mm 配对。在 (M,N,K)=(127,18944,3584) 和 (43,271,149)，同卡库通过抵消、错位和尾项检查，可作为工程分派。新的 MMAC tile 需要同时量化相对已发布内核与该库的差距。 数据见 results/engineering/operator_skills/depth11/comparisons.json。

每轮 MatMul 提案先读取当前 `hcu-hardware-v1` 快照。`gfx936` 与 FP16 输入可以选择 `isa_path` 路线，前提是同一候选的目标编译和设备包反汇编包含合法 `v_mmac_f32_16x16x16_f16` 证据。静态 opcode 只能证明编译产物存在矩阵指令，动态 MMAC 次数、利用率、occupancy 和实际带宽仍需 hipprof 或其他已校准计数器提供。缺少这些计数时在 `resource_prediction` 中保持 `source=prediction`，并把下一步设为 `measurement`。

快照中的 64-wide wavefront、80 CU、每块 65536 B LDS、每块 196608 个寄存器和 1024 线程上限用于筛选 tile、K tile、线程映射与流水级数。模型每轮只改变一个机制族，并在 `shape_ids` 中明确作用形状。提案必须同时引用冻结硬件 evidence ID 与父候选证据，候选的 grid、block、动态 LDS、VGPR、SGPR、设备包摘要和 Profile 只能沿同一 PCI 与形状绑定。
