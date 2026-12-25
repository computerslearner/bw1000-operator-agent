# HIP-Forge v7 设计文档：分层核心槽位 + 动作门控 + 冲突驱动自动拆族

**日期**：2026-12-25  
**分支**：`feature/hip-multishape-agent`  
**状态**：审阅完成，待用户终审批准（Reviewed, Ready for Approval）  
**基线版本**：`HIP-Forge v6.3`（提交 `412b11f`）

---

## 1. 背景与目标（Intent & Why）

在 `HIP-Forge v6.1–v6.3` 中，我们已脱离 TileLang 冻结初版 G0，完成了海光 BW1000（`gfx936` / Wave64 / 80 CU）上的“一体化从零生成 + 多形状原生 HIP 多 Agent 优化”闭环，并在两套模型上通过 10/10 算子全量审计（`Qwen3.8` 几何平均 4.11× / 95/100，`gpt-6.2-sol` 3.93× / 91/100，无模型骨架枚举上限 `Oracle` 为 4.74× / 98/100）。

实测暴露出制约系统突破 `Oracle` 上限的三个核心问题：
1. **代码改写被困在“尾部收尾小框”**：当前 9 个 `@SLOT` 全集中在尾部激活、仿射缩放或单次迭代 6 行累加（如矩阵乘 `GEMM_EPILOGUE` 仅有 1 行写回转换），真正决定性能上限的**主计算循环、批量向量访存、归约树和 K 维调度**全部锁死；模型只能在既有参数表里挑配置，上限被锁死在 `Oracle`（4.74×）附近。
2. **调度与门控短板白丢已有收益**：
   - 缺乏动作优先级与低收益槽位锁定，导致 `gpt-6.2-sol` 在两类矩阵乘 R8–R12 连续消耗 5 次和 8 次尝试去微修 `GEMM_EPILOGUE`（0 晋升），挤占了核心分块调优轮次；
   - `v6.1` 下 `layernorm_compat_v1` 与 `rmsnorm_v1` 的 `tall_narrow` 族实测已相对 `c0` 提速 2.3×–3.2×，却因短核抖动被判 `unstable` 并连败 2 轮触发冷却，整组退回慢 `c0`（拉低整题 20%–30%）；
   - `make_mmac_gemm_v2_hip` 的 `double_buffer` 模式在每次 K 维迭代内部重复判断 `if (full_mn && aligned_ab)`，带来额外标量分支开销，且 `make_mmac_gemm_kmaj_hip` 尚未开放任何槽位。
3. **多形状自动拆族未被充分验证**：现行 `configs/hip_multishape_regimes_v1.json` 预先将每个算子分成 4–7 个细族，`conflict_signal` 和 `split_rule_json` 极少触发，尚未证明“少先验/单组起步 + 冲突驱动自动拆族”能否在未见形状上媲美人工先验分组。

**本版（`HIP-Forge v7`）核心目标**：在完整保留现有核心底座（从零生成原生 HIP、多形状组合交付、无 1.5× 固定阈值的优化空间打分、四级门禁、双基线不退化、隔离 Debugger）的前提下，通过**动作门控止血 + 开放 4 类主力算子的核心计算/访存槽位 + 2 算子单组自动拆族试点**，在 BW1000 上用双模型（`Qwen3.8` 与 `gpt-6.2-sol`）同协议实测，验证：
- **目标 G1（止血追平）**：消除矩阵乘尾部槽位死磕与高收益波动误退慢 `c0`，试点算子相对 `v6.1–v6.3` 显著回升并逼近各自 `Oracle`。
- **目标 G2（突破骨架上限）**：至少在 2 个以上试点算子上，通过核心 `@SLOT` 源码改写产生净晋升，并在同卡评测下稳定**超越既有无模型骨架枚举上限（`Oracle`）**且未见泛化形状（Holdout `H01`/`H02`）无退化。
- **目标 G3（多形状自动拆族对照）**：在 2 个代表算子上完成 `--regime-mode single`（单组起步自动拆族）与 `--regime-mode prior`（人工先验分组）的同协议实测对照（含 Holdout 泛化表现）。

### 非目标（Non-Goals）与反目标（Anti-Goals）

- **非目标**：
  - 本轮不一次性改造全部 10 个算子的核心槽位（先在 4 类 5 个主力算子跑通并验证超越 `Oracle` 后，再决定是否扩至其余 5 个算子）；
  - 本轮不做正式多窗冻结验收（所有结果仍标为 `formal_performance_eligible=false` 开发阶段证据）；
  - 本轮不引入外部第三方库（如 rocBLAS / CK）作为候选实现，也不改变既有的 PyTorch 参考分母与数值容差。
- **反目标**：
  - **禁止放宽任何正确性、舍入、越界或生命周期门禁**（例如位精确 `atol=0`、`D05` 双舍入、输入只读保护、禁止 `==` 形状作弊）；
  - **禁止把核心槽位退化成无约束整核自由 diff**（必须锁定 `extern "C"` ABI、参数列表、对齐/越界尾块守卫及最终舍入位置，避免重蹈 `v4` 自由补丁 `0/12` 覆辙）；
  - **禁止把骨架默认代码顺手改快却记功给大模型**——任何对骨架默认路径的工程修复（如 `double_buffer` 分支外提）严禁修改默认基线，仅允许模型通过核心槽位自主改写触发，确保 100% 干净归因；同时 **不向 `SKELETON_CATALOG` 引入 `v6 Oracle` 未包含的新骨架工厂**（如 `make_mmac_gemm_kmaj_hip`），保证“超越 `Oracle`”严格归因于核心 `@SLOT` 改写与调度改进。

---

## 2. 硬性工程与实验约束（Constraints）

1. **硬件隔离**：BW1000 仅允许使用空闲计算卡 `{4, 5, 6, 7}`，**严禁触碰 0–3 号卡**（本地 `Qwen3.8-Flash-Next` vLLM 专用）；上卡前必须核验 `rocm-smi --showpids` / `--showuse`。
2. **远程与代码仓隔离**：远程执行与产物严格写入 `/srv/hlk-learning/hip-multishape-v3-20261223/overlay/`，绝不写入根目录 `/` 或修改 `/srv/shaowenjie-storage/hlk`；本地绝不触碰或暂存并行 Codex 的未提交文件。
3. **凭据安全**：外部模型接口（`gpt-6.2-sol`，`/v1/responses`，`reasoning={"effort":"high"}`）鉴权仅通过环境变量 `OPENAI_API_KEY` 传入，禁止写入任何代码、日志、回执或归档 JSON。
4. **科学诚实与双基线隔离**：保持 `Agent` 与 `Oracle (NO LLM)` 严格分列；区分 `vs c0` / `vs PyTorch` / `vs Oracle`；所有默认骨架在未打槽位补丁时保持与 `v6.3` 现有单测 100% 兼容。

---

## 3. 备选方案与已选路线（Approaches）

在对齐阶段对比了三条路线：
- **路线 A（分层核心槽位 + 动作门控）**：补齐调度短板，并将 `@SLOT` 从尾部小公式扩展至搬运、主循环、归约树和 K 维调度；兼顾高合法率与突破 `Oracle` 的潜力。
- **路线 B（多形状自动拆族 + 轻量路由）**：聚焦单组/粗组冲突自动拆族与小形状分发瘦身，但代码上限仍被锁在现有骨架内。
- **路线 C（受控整核重构）**：自由度最高，但此前 `custom_hip_patch` 在 `v4` 为 `0/12` 晋升，对本地 `Qwen3.8` 容错风险过高。

**最终选定：组合路线（A+B），先 4 类主力算子双模型试点**：
- 以 **路线 A** 为主干，落地全算子通用的动作门控与波动保底 + 4 类 5 个主力算子的核心槽位；
- 同步在 2 个代表算子上叠加 **路线 B** 的 `--regime-mode single` 冲突驱动自动拆族试点；
- 5 个主力算子与 2 个自动拆族试点均在完全统一的 `v7` 协议下完成 **本地 `Qwen3.8` + 高推理 `gpt-6.2-sol`** 双模型实测，验证超越 `Oracle` 后再决定全量推广。

---

## 4. 详细技术设计

### 模块一：调度止血与分层动作门控（`agent/hip_skeleton_agent.py`）

#### 1.1 槽位分级与失败锁定
在 `optimization/hip_gfx936_library.py` 中为每个 `@SLOT` 显式标注层级元数据 `tier`（`"core"` 或 `"epilogue"`）与 `max_chars`（`"core"` 为 `8192`，`"epilogue"` 为 `4096`）。

在 `agent/hip_skeleton_agent.py` 的 `regime_state[rid]` 中新增按族追踪字段：
- `skeleton_attempts: int`（该族累计尝试的骨架次数）
- `slot_failures: dict[str, int]`（该族每个 `slot_id` 的连续失败次数，一旦该槽位晋升则清零）
- `jitter_strikes: int`（该族高收益 `unstable` 复核后仍抖动的次数，单独统计）

**硬门控规则（同时体现在 Judge 可见列表与执行阶段强校验）**：
1. **`epilogue` 槽位门禁**：
   - 仅当该族已晋升（`promoted_count >= 1`）**且**已尝试足够骨架配置（矩阵乘算子 `skeleton_attempts >= 2`，其余算子 `>= 1`）时才解锁；
   - 任意 `epilogue` 槽位在某族上连续失败 **1 次**（`epilogue_slot_fail_cap = 1`）即在该族永久锁定（从 `editable_slots` 中移除；若 Coder 仍输出该槽位，在进入编译前直接拦截并提示改选核心槽位或骨架参数）。
2. **`core` 槽位门禁**：
   - 只要该族已晋升（`promoted_count >= 1`）即解锁；
   - 任意 `core` 槽位在某族上连续失败 **2 次**（`core_slot_fail_cap = 2`）后在该族锁定，避免无限死磕同一槽位。
3. **跨动作安全降级与重置规则（工程决策）**：
   - 当某族所有可用槽位均已锁定时，`use_slot` 自动置为 `False`，Judge 与 Coder 只能回到 `instantiate_skeleton`、切族或 `stop_early`；
   - **新骨架晋升自动解锁**：每当某族成功晋升了一个**新骨架**（`instantiate_skeleton` 获 `kept=True`）时，清空该族的 `slot_failures = {}`（因新骨架内部的循环体已变，例如从 `reg_prefetch` 切到 `double_buffer` 或从 `two_pass` 切到 `half_regs`）；
   - **非性能失败不误锁槽位**：因 Pareto `conflict_signal` 或首次 `jitter_strike` 被拒绝的尝试**不计入** `slot_failures`（仅编译、预检、精度报错或明确无增益/退化才累计槽位失败次数）。

#### 1.2 未晋升族保底与高收益波动防误杀（工程决策）
1. **未晋升族优先权重**：在 `_compute_optimization_headroom` 中，当 `promoted_count == 0` 时基础分从 `+3` 提升为 `+5`（确保仍停留在慢初版 `c0` 的族在 Judge 排序中绝对优先于已经晋升的族，避免遗留慢 `c0` 空洞）。
2. **高收益波动单次复核与免冷却重试**：
   - 保持 `v6.2` 严格的 Gate 3 单次复核门槛（`d <= 0.1`、`iqr <= 0.1` 不变），且保持 `keep = (not loss_shapes) and bool(gain_shapes)`（首轮已出现清晰 `gain` 且无 `loss` 时直接晋升，不因另一形状 `unstable` 而误降级）；仅当 `not loss_shapes and not gain_shapes and any(st == "unstable") and max(min_sp.values()) >= 1.15` 时触发单次严格复核；
   - 若某**未晋升族（`promoted_count == 0`）**在复核后仍因环境噪声呈 `unstable` 但 `max(min_sp) >= 1.50`，首次仅记入 `jitter_strikes += 1`、**不计入 `consecutive_failures` 冷却计数，且不将该组 `knobs` 写入 `tried_knobs`**，允许 Agent 在下一轮相对安静的窗口重试该高收益配置（第 2 次仍抖动才计入冷却并拉黑该配置）。
3. **Gate 0 块线程常量误报精确修复（用户已确认）**：
   - 修复 `optimization/hip_verifier.py` 中 `SINGLE_SHAPE_HARDCODED_DIMENSION` 的正则误报：检查前剔除注释行、`__launch_bounds__(...)` 声明以及明确标识线程块/波前大小的 `constexpr int (TPR|BT|BLOCK_THREADS|THREADS)` 常量，使 `reduce_sum_v1` 的 `512`/`1024` 线程骨架不再被误判为硬编码输入维度 `512`/`1024`；对循环边界、索引偏移和数组大小中的真实张量维度硬编码仍保持 100% 严格拦截。
4. **止血回归验证项**：除 5 个核心试点算子外，用 `v7` 对 `rmsnorm_v1` 补跑一次止血回归（`layernorm_compat_v1` 已在 5 个核心试点内），验证高窄组不再退回慢 `c0`。

---

### 模块二：4 类主力算子的分层核心槽位（`optimization/hip_gfx936_library.py`）

**核心原则**：
- 保持**所有骨架在未打补丁时与 `v6.3` 默认生成代码语义一致**（唯一例外：若对 `make_mmac_gemm_v2_hip` 的 `double_buffer` 循环内分支做外提，须提供独立开关或仅作为模型可在 `GEMM_K_LOOP_SCHEDULE` 中实施的优化，**绝不偷偷改默认基线把工程优化记给模型**！本设计决定：**保持 `double_buffer` 默认代码不变，由模型通过 `GEMM_K_LOOP_SCHEDULE` 槽位自主实施分支外提与循环调度**，确保 100% 干净归因！）。
- 遵循 `extract_slots` 无嵌套约束：新核心槽位与既有尾部槽位互不嵌套；原 `REDUCE_VEC8_ACCUM` 与新 `REDUCE_MAIN_LOOP` 重叠，因此在 `make_reduce_sum_hip` 中由 `REDUCE_MAIN_LOOP` 替代 `REDUCE_VEC8_ACCUM`（保留其向后兼容注释说明）；`ADD_RELU_VEC4` 与 `ELEMENTWISE_MAIN_LOOP` 重叠，同理在 `make_add_relu_hip` 中由 `ELEMENTWISE_MAIN_LOOP` 替代 `ADD_RELU_VEC4`；`LAYERNORM_AFFINE` 和 `GEMM_EPILOGUE` 位于独立 `__device__` 辅助函数内，与新核心槽位零重叠，可并存并按 `tier` 分级门控。

#### 2.1 四个新增 `core` 槽位精确规格

| 试点算子 | 工厂函数 | 新增核心槽位 ID（`tier="core"`） | 槽位边界（锁死什么 vs 允许改什么） | 模型可探索的典型 `gfx936` 优化方向 |
|---|---|---|---|---|
| `add_relu_fp16_v1` | `make_add_relu_hip`（`vec_width==8`） | `ELEMENTWISE_MAIN_LOOP` | **锁死**：`aligned` 16B 对齐检查、`n_vec`、`av/bv/ov` 指针、`base`、以及 `blockIdx.x==0` 的标量尾部。<br>**开放**：`for (int it = 0; it < IPT; ++it)` 主循环体。 | ① 批量预读 `uint4 ar[IPT], br[IPT]` 提高显存级并行（MLP）；② 大流式形状使用 `__builtin_nontemporal_load/store` 绕过 L2 污染；③ 用位运算 / `__hmax2` 消除多余 FP32 转换（须过位精确 `atol=0` Gate 2）。 |
| `reduce_sum_v1` | `make_reduce_sum_hip`（`vec_width==8`） | `REDUCE_MAIN_LOOP` | **锁死**：`row` 越界检查、`accum_val` 定义、16B 对齐检查、标量尾部循环、以及末尾 wave64 / block 归约写回。<br>**开放**：`for (int i = lane_in_row; i < n_vec; i += TPR)` 主归约循环体。 | ① 2×/4× 循环展开 + 多路独立累加器打破 FP32/FP64 加法延迟链；② 批量预取 `uint4` 隐藏长行 HBM 延迟；③ 调整 8 元素局部归约树顺序（须过 `1e-5` 严格抵消用例）。 |
| `layernorm_compat_v1` | `make_layernorm_hip`（`half_regs` & `two_pass`） | `LAYERNORM_STATS_REDUCE` | **锁死**：`aligned_vec8` 检查、`cache_v[]` / `tail_h` 声明、`reduce_mean_block` / `reduce_var_block` 后接的仿射写回循环（及独立 `LAYERNORM_AFFINE` 槽）。<br>**开放**：主段均值与中心化方差两段统计循环（产出 `mean` 与 `inv_std`）。 | ① 在寄存器内做 2×/4× 展开多路累加隐藏延迟；② 利用 `fmaf` / 双路累加优化平方差归约；③ 在 `two_pass` 中调整访存顺序与预读策略（须严格守住 FP32 中心化方差精度契约）。 |
| `matmul_v1` & `matmul_bias_silu_v1` | `make_mmac_gemm_v2_hip`（仅 `reg_prefetch` & `double_buffer`；`sync` 保持简单回退无核心槽；`kmaj` 本轮不入 `SKELETON_CATALOG` 以保证 `vs Oracle` 公平归因） | `GEMM_K_LOOP_SCHEDULE` | **锁死**：函数签名、`__launch_bounds__`、LDS 声明、`load_tile_*` / `prefetch_*` / `commit_*` / `compute_tile` 辅助 lambda 及 `slot_gemm_epilogue` 写回；在 `reg_prefetch` 下 K 尾块掩码循环也锁死在槽外；在 `double_buffer` 下为保持默认基线字节级一致，将统一 K 循环整体包入槽内（由 Gate 2 全量 10 形状含 `M04` 尾块与 `D05` 双舍入校验兜底边界安全）。<br>**开放**：主 K 维循环调度与预取/计算交错结构。 | ① 在 `double_buffer` 模式下由模型自主将 `full_mn && aligned_ab` 分支外提到 K 循环外，消除每次迭代冗余分支；② `#pragma unroll 2` / 4 展开 K 循环；③ 插入 `__builtin_amdgcn_sched_barrier(0)` / `s_setprio` 优化指令发射与 LDS/VALU 重叠；④ 在 `reg_prefetch` 中重排预取与计算交错节奏。 |

#### 2.2 核心槽位静态安全护栏升级
在 `apply_slot_patch` 中新增针对 `core` 槽位的轻量静态检查（不阻塞合法 HIP 写法）：
1. **字符上限按层级区分**：`core` 槽位放宽至 `8192` 字符，`epilogue` 保持 `4096` 字符；
2. **禁止预处理器宏篡改**：禁止槽位内出现 `#define`、`#undef`、`#include`（防止覆盖 `HIP_DIM_*`、`BM/BN/BK` 等常量宏）；
3. **大括号平衡预检**：剥离字符串和注释后检查 `{` 与 `}` 数量严格相等，提前在 Gate 0 拦下明显语法残缺，减少无效 `hipcc` 调用；
4. **明确禁止 CUDA 专属原语**：延续 `_FORBIDDEN_SLOT_TOKENS`（禁止 `__shfl_*_sync`、`0xffffffff`、`wmma`、`cp.async` 等），继续由 Gate 0（`preflight_hip_variant`）+ Gate 1（`hipcc`）+ Gate 2（全量数值与生命周期）+ Gate 3（同卡双基线计时）把关。

#### 2.3 让 Judge 与 Coder 读懂核心槽位
- 在 `describe_slots_for_source` 返回的每条槽位信息中增加 `tier`（`"core"` / `"epilogue"`）字段，并在描述中给出针对 `gfx936` 的可执行方向提示（如 `max_chars`、可见局部变量名列表，防止 Coder 猜错变量名导致编译报错）。
- 更新 `SYSTEM_JUDGE_SLOT*` 与 `SYSTEM_CODER_SLOT` 提示词：当存在未锁定的 `core` 槽位且当前族硬件指标显示访存停顿（`l1_stall` / `l2_read_amp`）或主循环瓶颈时，优先尝试 `core` 槽位；仅在骨架与 `core` 槽位无明显空间后才考虑 `epilogue` 槽位。

---

### 模块三：多形状自动拆族试点（`--regime-mode single`）

在 `optimization/hip_multishape.py` 与 `agent/hip_skeleton_agent.py` 中新增 `--regime-mode` 参数（取值 `"prior"` | `"single"`，默认 `"prior"` 保持完全向后兼容）：

1. **单组起步配置与轮次预算（用户已确认）**：
   - 当 `--regime-mode single` 时，忽略 `configs/hip_multishape_regimes_v1.json` 中的多族先验规则，在内存中动态构建单一起始分组 `"all_shapes"`（匹配该算子全部 10 个开发形状与未见 Holdout 形状），自动开启 `allow_custom_splits=True`、`max_custom_splits=3`；
   - **明确轮次口径**：`--regime-mode single --rounds 0` 固定以 **6 轮起步**，每次成功应用拆族自动 **`+2` 轮**，封顶 **12 轮**（`6 + 3×2 = 12`）。报告汇总脚本（`analysis/hip_thesis_summary.py`）同时提取并报告 **等轮次截点成绩**（`add_relu_fp16_v1` 截断至第 8 轮、`reduce_sum_v1` 截断至第 9 轮，与 `prior` 模式严格同预算对比）和 **完整终点成绩**（展现自动拆族全流程收敛上限）。
2. **增强 `conflict_signal` 与严格沿用既有拆族 Schema（工程决策）**：
   - **严格沿用既有单谓词 Schema** `{"parent_regime", "child_regime", "expr", "op", "threshold"}`（完全兼容 `validate_custom_split`、`analysis/hip_multishape_audit.py` 及已有单测，天然支持取模 `N % 8 >= 1` 与最多 3 级链式切分，无需引入复合谓词绕过 `==` 检查的新风险）；
   - 当 Gate 3 检测到 `gain_shapes` 与 `loss_shapes` 同时非空时，在 `conflict_signal` 中附带每形状的几何维度字典（`shape_dims: {sid: {"M": ..., "N": ..., "K": ..., "NUMEL": ...}}`），帮助 Judge 准确写出单调不等式切分规则（例如 `{"parent_regime": "all_shapes", "child_regime": "small_numel", "expr": "NUMEL", "op": "<=", "threshold": 65536}`）；
   - **冲突不计冷却惩罚**：当本轮因 `conflict_signal` 被 Gate 3 拒绝时，不增加 `consecutive_failures` 与 `slot_failures`，并把该族的 `optimization_headroom` 加上 `+4`（reason=`"pareto_conflict_needs_split"`），促使 Judge 在下一轮优先发出 `split_rule_json`。
3. **拆族后的父版继承策略（工程决策）**：
   - 拆族产生 `(parent_regime, child_regime)` 后，若父族已晋升过版本 `pvar`（`portfolio.variants.get(pr)` 非空），则将 `portfolio.variants[cr] = pvar`、立即重新注册 `parent_bundle_id`（确保子族 Gate 3 相对 `pvar` 计时），并把子族各形状的历史 `shape_min_vs_g0` / `shape_timings` 迁移给 `cr`；若父族尚未晋升，则子族从 `c0` 起步；
   - 无论是否继承 `pvar`，新拆出的 `child_regime` 均以 **`promoted_count = 0`** 起步（保留 `+5` 未晋升优先权，促使 Judge 优先为子族寻找专属骨架解决形状冲突，随后再解锁 `core` 槽位）。
   - 拆族规则序列化保存在最终 `MultiShapePortfolio.custom_splits` 中，由 `resolve_for_dims` 在 Holdout `H01`/`H02` 盲测时自动生效，零调参泛化。
4. **试点算子与独立扩展 Holdout 文件（用户已确认）**：
   - 选 **2 个代表算子** 做 `--regime-mode single` vs `--regime-mode prior` 严格同协议对照：`add_relu_fp16_v1`（1D，256～16M 元素）与 `reduce_sum_v1`（2D，短行/宽行/高窄/奇尾）；
   - **不修改既有冻结文件 `configs/paired_agent_holdout_v1.json`**；新建独立的 **`configs/hip_v7_pilot_holdout_v1.json`**，原样保留已登记的 3 算子（`matmul_v1`、`layernorm_compat_v1`、`reduce_sum_v1`）未见形状，并为 `add_relu_fp16_v1`（如 `H01=524288`、`H02=3000007` 覆盖中等对齐与大非对齐流式）和 `matmul_bias_silu_v1`（复用与 `matmul_v1` 相同的 `H01`/`H02` 矩阵几何）补齐 2 组未见泛化形状，通过 CLI 参数 `--holdout-spec` 传入，保证 5 个试点算子全部具备零调参泛化检验且不影响旧 `v6` 审计口径。

---

## 5. 验证策略与实机评测矩阵

### 5.1 本地与远程离线测试（上卡前必过）
1. `tests/test_hip_gfx936_library.py`：
   - 验证 4 类 5 个试点算子的新增 `core` 槽位均可被 `extract_slots` 正确提取，无嵌套、无重名，且未打补丁时生成代码与默认契约一致；
   - 验证 `apply_slot_patch` 的新静态护栏（`#define` 拦截、大括号不平衡拦截、`core` 8192 字符上限、正确 `tier` 标注）。
2. `tests/test_hip_skeleton_agent.py`：
   - 单元测试 `epilogue` 槽位前置门控（矩阵乘 `skeleton_attempts < 2` 时不可见/被拦）、1 次失败即锁定、以及晋升新骨架后自动重置 `slot_failures`；
   - 单元测试 `core` 槽位 2 次失败锁定、`conflict_signal`/`jitter_strike` 不计 `slot_failures` 与自动回退骨架；
   - 单元测试高收益 `unstable` 单次复核（保持 `gain + unstable` 首轮不误降级）与未晋升族首次抖动不计冷却、不写入 `tried_knobs`；
   - 单元测试 `hip_verifier.py` Gate 0 精确豁免 `__launch_bounds__(512/1024)` 与块线程 `constexpr` 常量，同时仍严格拦截真实张量维度硬编码；
   - 单元测试 `--regime-mode single` 完整模拟闭环：初始 1 组（6 轮起步，拆族 +2 封顶 12）→ 触发 `conflict_signal` → 应用单谓词 `split_rule_json` → 子族继承父版并从 `promoted_count=0` 起步 → Holdout 路由解析通过。
3. 远程 BW1000 `hipcc` 实编译烟测：确认 5 个试点算子的默认骨架 + 各 1 份代表性核心槽位补丁均能被真实 DTK `hipcc` 编译并通过 Gate 2 正确性检查。

### 5.2 BW1000 实机双模型对照矩阵（Cards 4–7 独占，严格审计）

| 实验批次 | 算子范围 | 协议与模型 | 核心检验指标 |
|---|---|---|---|
| **主试点（路线 A）** | `add_relu_fp16_v1`、`reduce_sum_v1`、`layernorm_compat_v1`、`matmul_v1`、`matmul_bias_silu_v1`（共 5 算子） | 统一 `v7`（`--from-scratch --enable-slot-patch --allow-custom-splits --rounds 0`），分别跑 **本地 `Qwen3.8`** 与 **高推理 `gpt-6.2-sol`** | ① `core` 槽位净晋升次数；② 对比各自 `v6.1–v6.3` 增幅；③ 能否在 ≥2 个算子上稳定超越 `Oracle`；④ Holdout `H01`/`H02` 无退化 |
| **止血复核** | `rmsnorm_v1`（1 算子） | 统一 `v7`（`Qwen3.8` + `gpt-6.2-sol`） | 验证 `tall_narrow` 不再因抖动误退慢 `c0`，均值回升逼近 `Oracle`（11.06×） |
| **自动拆族试点（路线 B）** | `add_relu_fp16_v1`、`reduce_sum_v1`（2 算子） | `v7` + `--regime-mode single`（`Qwen3.8` + `gpt-6.2-sol`） | ① 自动拆出有效几何族数量；② 与 `--regime-mode prior` 在 10 开发形状 + Holdout `H01`/`H02` 上的加速比差距 |

每项运行完成后均须通过 `python -m analysis.hip_skeleton_audit` 审计为 `PASS`，归档至本地 `results/hip_v7_core_slots_20261226/`，零凭据泄露，并汇总更新 `analysis/hip_thesis_summary.py` 与设计方案文档第 15 节。

---

## 6. 留给实施者的决定（Left to the Builder）

以下实现细节可在计划与编码阶段按既有工程风格自行敲定，无需反复回问：
- `describe_slots_for_source` 中各新核心槽位具体的可见变量提示文案与默认提示词精炼措辞；
- `hip_skeleton_agent.py` 中 `regime_state` 新增字段的 JSON 轨迹落盘键名及 `analysis/hip_skeleton_audit.py` 的兼容读取逻辑；
- 远程测试任务在 Cards 4–7 上的并发排班队列脚本（严格遵守上卡前检查 `rocm-smi` 与禁止 0–3 号卡原则）；
- `analysis/hip_thesis_summary.py` 中 `v7` 对比表格与插图的排版样式。
