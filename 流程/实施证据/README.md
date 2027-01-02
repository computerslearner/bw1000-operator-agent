# 毕设工程证据与外部依赖索引

<a id="step4-d-23b7e63"></a>
## Step 4 正式实验 · Checkpoint D

2027-01-02 22:06:09 北京时间锁定系统 `23b7e630bf3605b0e8058f1253256c1059c89f5d`。仅修正离线传输测试断言的 `94111f4` 不改变候选系统。本节依照[锁前登记](../../tasks/plan.md#hip-forge-qwen-v7v2)区分系统封存和第 6 节实验达标情况。开发期两个已披露的慢点按原观测保留，旧卡缺测不补入主表。

运行根为 BW1000 的 `/srv/hlk-learning/hip-forge-qwen-v7v2`。只读 `checkpoint-d/manifest.json` 的 SHA-256 为 `902c390ee14a659c04e2d8f6cdd46d57a8b61a7e4a6cbfbfee5bf93adcbb5415`。以此独立核对 [本地清单](../../results/engineering/hip-forge-qwen-v7v2/verification/step4-q08-23b7e63.json) 与服务器清单。原始收据保留在服务器。418 项 Q08 文件摘要、两套部署身份、各卡校准、192 个正式入口、12 个反馈回放位置及执行顺序均已登记。启动器及清单权限均为 0400。

| 验证 | 证据与结果 |
|---|---|
| 复建与身份 | `q08-d-main/observations` 下的 `environment.json`、`weights.log`、`redirects.json`。145 个模型文件逐项核验，旧错绑 11/11 拦截 |
| 安全包 | 主集与公开新题分别见 `q08-d-main`、`q08-d-public` 下的 `observations/safety-proof.json`。6、7 号卡按预登记各 7 题，14/14 首验和独立重载通过。五个正式部署重新绑定验证通过 |
| 负例与路由 | `q08-d-main/observations/q08/evidence.json`。受控拆分未晋升，原包 10/10 重载并重新计时。错父版、错 PCI、破坏快照及替换封包清单均被拒绝。140 项独立环境测试通过，含模拟盲集、K 越权、F 篡改、S/M 及三栏账本 |
| 离线回归 | `offline-q08-d.json`。1213 通过，26 项失败集合与既有基线一致，HIP 473 项全过。首次断言不匹配的记录仍在 `q08-tests.xml`，修正后的独立记录为 `q08-final.xml` |
| 正式结果 | `step4-evidence` 按阶段和成员记录。Q07a 先由 6 号卡 ReduceSum、7 号卡 MatMul 启动。后续阶段单列。百炼仅 qwen4-max，按现有 Profile 配对同 d0 与评测输入，云端生成请求不含采样 seed |

### Q07a 外部争用与 F 复核

2027-01-03 依用户授权，外部设备争用中断的搜索沿用首次合格自主 C0、同一登记路径、原 PCI 与 D 身份重新完整运行。原始请求和窗口全数保留，消耗独立累计。此授权只适用于外部争用，不允许因速度或数值失败重抽。服务器 `step4-evidence/external-contention-archive/first-index.json` 与[本地归档索引](../../results/engineering/hip-forge-qwen-v7v2/verification/step4-2a-external-contention.json) 的 SHA-256 均为 `093ad79908b161a61ebd99532ed622e0eea5e82775cdce2f72ec43d190089803`。

| 原身份 | 已确认的中断事件 | 原搜索成本 |
|---|---|---:|
| d001 MatMul d0-M | 第七轮五次准入为 99%、99%、88%、84%、89% | 59,340 token |
| d002 MatMul d0-K | 第二轮确认窗口计时前负载 99% | 16,214 token |
| d015 MatMul+Bias+SiLU d0-M | 第六轮计时前负载 100% | 33,656 token |

连同 d005、d006 的缺父版状态共 826 个文件及目录项按原相对路径核验。每批 `before.json` 保存各文件摘要，`verified.json` 锁定该清单。d015 对应的下游尚未执行。无自主 C0 导致的缺配单列。

**d003 MatMul d0-F** 的原始终验为 1.4970×，4/10 达到 1.5×，1 个小于 1×。保留原始 `result.json`、请求与 `changed fixed planning view` 记录。复算时分组顺序和 `static_elf` 指标列顺序不同。将独立审计子进程的 PYTHONHASHSEED 分别设为 123 和 987，得到相同的复算摘要，现有证据不足以将差异归因于随机哈希种子。原 JSON 保存时按键排序。从任务分组与同次 Roofline 收据恢复内存顺序后，原 offer 摘要不变，完整请求、16 步封存计划、实际决策、三栏账本、100 个计时窗口与重载均通过独立复核。按终验参加 M/F 配对，保留审计告警，不重搜。详见 `step4-evidence/stage-2a/d003-search-7/fixed-order-review.json`。后续同类告警按同一口径复核。

<a id="hip-forge-qwen-acceptance"></a>
## HIP-Forge Qwen3.8 连续开发验收

<a id="step37-2b99e67"></a>
### D 前三项合入 · 2b99e67

相对 `6437cac` 仅增加模型协议、公开契约与独立评测回退。规划、搜索、目录、提示词、原十题契约、计时与门禁保持原样。本轮未发模型请求，未重搜主集，开发结果保持 `formal_performance_eligible=false`。

| 提交 | 已核验范围 | 未覆盖范围 |
|---|---|---|
| `b63ed01` | 百炼兼容端点注册 qwen4-max、deepseek-v4-pro、qwen3.8-27b。仅凭环境变量 DASHSCOPE_API_KEY 鉴权。离线验证顶层思考开关、半额且不超过 8192 的推理预算、严格 JSON、三栏分账和请求落盘脱敏 | 未调用外部服务。实际账号权限和服务端对复杂 schema 的支持仍待冻结后验证 |
| `3c501c0` | Level 2 残差 LayerNorm 与 Level 3 SDPA 各 10 基础、7 扩形。按输入轴声明构建 ABI，加入 B/S/D 尾部探针。两个安全包 Gate 0 通过，三种输入各覆盖 17 个几何，共 102 次 CPU 参考核对 | 未做新题实卡编译、数值验收或搜索 |
| `2b99e67` | 仅首选路由 ELF spill 时在 C0 前检查包内并行恢复。保留原数值恢复、资源校验、正确性和生命周期检查 | 无路由修改、无计时择优。非 spill 慢点照录 |

**原包重载。** 服务器 `/srv/hlk-learning/hip-forge-qwen-v7v2/step37-2b99e67-spill-01`，系统 `2b99e673162aaf71df1b825c4276ed916d598dc8`。7 号卡 PCI `0000:9e:00.0` 五次采样准入。直接只读加载 `step36-6437cac-main-01/observations/expand/matmul_v1/package.json`，复核父版、提交、合同、输入和路由。原包文件 SHA-256 `352e89326669e4ed4a1259a5460e16b3658ffa53cddf9b81ef54d1bb7bf4197a`，路由摘要 `618159f0e979a96e5f552e26c0388fa0fd0b1a1686925f4635583a19c55724c2`。7 个首选设备图和 28 组输入哈希与旧批一致，选定图 VGPR/SGPR spill 均为零。

| 首选路径 | 几何数 | 旧版完整调用加速比 | 本次完整调用加速比 |
|---|---:|---|---|
| VGPR spill 3、1，原 C0 改由并行变体接管 | 2 | 0.0814×、0.0697× | 1.1496×、1.0123× |
| 直接路由低于 0.5× | 2 | 0.3972×、0.4577× | 0.3957×、0.4579× |
| 其他直接路由 | 3 | 0.7977×、0.6898×、1.9389× | 0.8151×、0.6881×、1.9402× |

本次 7/7 正确，3/7 达 1×，1/7 达 1.5×，仍有 2 个 <0.5×。4、5 号卡显存各占约 97%，原先四题 26 个几何继续记缺测。其余已测题保留原批次身份。本轮没有同版 82 个几何总成绩，未锁定 D，未启动 Step 4。

**复核入口。** 部署内 `observations/dev-audit.json` SHA-256 `f6c04714478ecd5e24acbed797e100778c4e2319cdcf76ccbab1886872b327d8`。原始观测位于 `observations/expand/matmul_v1/`。本地 `results/engineering/hip-forge-qwen-v7v2/verification/` 保存以下摘要。

| 文件 | SHA-256 |
|---|---|
| `step37-2b99e67-hardware.json` | `91f05ea2b1863b7c1042643e79303f4178edaea75f17b0b1964cb113459a8f0d` |
| `step37-2b99e67-offline.json` | `22aa3c563c634ca3d52649006500f9789c6447665b7bceb047e45cc72ed42da6` |

Linux 全仓 1209 项通过，另有 204 子测试通过，26 项失败与原基线及上版逐项相同。HIP 469 项全过。原 Q08 等 20 项离线预检和新增 6 项协议、回退及契约检查通过，未读取正式盲集或执行正式 Q08。

<a id="step36-6437cac"></a>
### Step 3 定向续建 · 6437cac 主集子集通过，扩形未放行

系统 `6437cac5ef5906e98ab1fd6533fe32dc295d2421`，Qwen3.8-Flash-Next、M、硬件规划、selective、d0。每题仅一次起点流程。4、5 号卡被其他服务占用，首次发起生成前将 MatMul、ReduceSum 两个完整配对组分别登记到 7、6 号卡，重做安全包双验与校准。6、7 号卡分别绑定 PCI `0000:bf:00.0`、`0000:9e:00.0`。组内从起点到终验和扩形始终同卡。保留 `temp/pre-placement.json`，未修改仓库的预登记配置。所有观测均为开发证据，`formal_performance_eligible=false`。D 未锁定，未启动 Step 4。

**六条搜索的独立终验。** 各题 10 个形状，完整调用相对 PyTorch 的几何平均和最低值。相对 P0 为同轨迹完整调用比，B 辅助单列。最后两列为起点和搜索分别花费的 token 与秒数，秒数取整。

| 题目 | 卡 / P0 | 轮次 / 晋升 | 几何平均 / 最低 | ≥1.5× / <1× | 相对 P0 | 起点 / 搜索 token | 起点 / 搜索秒 |
|---|---|---|---|---|---:|---:|---:|
| MatMul+Bias+SiLU | 6 / C0 | 16 / 8 | 2.2038× / 1.0338× | 5 / 0 | 4.1281× | 7194 / 151406 | 313 / 4206 |
| MatMul | 7 / C0 | 16 / 11 | 1.8140× / 1.0334× | 7 / 0 | 6.8140× | 7073 / 117895 | 342 / 4318 |
| ReduceSum | 6 / B | 8 / 7 | 2.2854× / 1.5048× | 10 / 0 | 2.3634× | 16788 / 53008 | 550 / 1261 |
| Softmax | 7 / C0 | 12 / 5 | 3.1291× / 1.4903× | 9 / 0 | 2.4244× | 5733 / 73583 | 203 / 1985 |
| GELU | 6 / C0 | 2 / 1 | 1.7825× / 0.9428× | 7 / 1 | 1.1569× | 5321 / 20532 | 217 / 562 |
| LogSoftmax | 7 / C0 | 1 / 0 | 1.7102× / 1.0720× | 7 / 0 | 0.9981× | 5607 / 28936 | 201 / 929 |

四道原题 40/40 正确，31/40 达 1.5×，零低于 1×。两道无目录题均因下一次动作预算不足停止，终验仍通过，20/20 正确，19/20 达 1×，14/20 达 1.5×。六条轨迹均在预算内，账本与窗口复核一致。起点 8 次请求，提示、正文、推理分别 15297、4267、28152 token。搜索 79 次请求分别 339370、15986、90004 token。合计 493076 token，两阶段各任务时长合计 15088 秒，含并行时段，不含独立诊断、扩形、校准或撤销。55 轮有 1 轮 `duplicate_device_code`，另有 2 次编译前配置重复拦截。无同起点的新旧消融或同卡 v7(v2) 正式重测，不推断十题成绩。

**三项改动。**

- `f5f837c` 在 B 数值失败时尝试封存的 FP32 分块轮转累加，保留原阶段舍入和串行末级恢复。受控检查 17/17 正确，16 次 B、1 次并行恢复 1.3882×。另强制先试分块的主集检查中 4/10 数值超差，由 B 接管。自然扩形原超差点由并行路径恢复到 1.3881×，旧串行观测 0.0503×。受控结果未计入搜索或扩形。
- `45812e8` 按剩余时间分配 selective 自主生成和修复的推理额度，保留 16384 合并上限。5/6 自主首稿通过。LogSoftmax 首稿用时 201 秒。ReduceSum 首稿、两次修复均未通过数值验证，实耗推理 3455、3711、639 token。第四条为预算停止，未发出请求。B 续搜成功，未计自主成功。
- `6437cac` 由联合合法域约束独立字段。旧融合题 27 次请求中 13 个已知非法组合全部被拦截，另有 1 个原先记为重复的组合也不合法。两次独立服务夹具确认可分别选择 bk 32、16。新融合题与 MatMul 均有 14 轮目录动作，分别发出 16、14 次选参请求，未见非法联合配置。bk 为 16、32、64 的次数分别为 1、11、4 和 1、5、8。融合题上一版 1.2750×、4 个 <1×、搜索 215422 token，本轮搜索少 29.7%，仅描述两批观测。

**源码与局部撤销。** GELU 首轮协同改写整组未通过，第二轮合法拆分保留 3 个形状的源码及启动改动。LogSoftmax 动态槽位越界后修复，实测未晋升。均无可独立归因的同启动源码晋升。原题中 3 次同启动源码晋升仅 Softmax 第 7 轮保留完整变体。对其 `SOFTMAX_MAIN_LOOP` 实际撤销、重编译、验对并复原父图，同 PCI 五窗口重新计算后，两个形状的保留版相对撤销版分别为 1.1226×、1.0393×，均判为增益。MatMul 第 7 轮槽位正文保留，但第 13 轮变体改变，终版撤销合格数为零。另对第 7 轮原父子做受控撤销，单个形状 1.2097×。ReduceSum 第 6 轮改写被第 8 轮目录替换。撤销零模型请求、未回写，不能据此认定算法创新。

**独立扩形。** 计划 82，完成 56，正确并计时 56，42/56 达 1×，34/56 达 1.5×。选定图双 spill 均为零，无崩溃、无模型请求。路由 31、C0 18、流式 6、并行数值恢复 1。ReduceSum、Softmax、LogSoftmax 各有两次流式接管。SwiGLU 和 Residual+RMSNorm 只在原 PCI 上重载原包，不计作新搜索。4、5 号卡显存各约 97%，RMSNorm 7、Add+ReLU 6、LayerNorm 7、SiLU 6 共 26 个几何缺测，未换卡或引用旧值补数。

**停止依据。** MatMul 的 4 个扩形低于 0.5×。其中两次直接命中 `irregular_tail`，启动 16、40 块，实测 0.3972×、0.4577×，没有动态 CU 占用率证据。另两次 `wide_long_k` 首选图编译后 VGPR spill 分别为 3、1，未执行，回退 C0 后为 0.0814×、0.0697×。没有按扩形耗时改写路由。即便补齐缺测也无法消除本批已记录的失败。

**复核入口。** 服务器根 `/srv/hlk-learning/hip-forge-qwen-v7v2/`。各部署的原始结果保存在 `observations`，主部署另含 `grammar-replay.json`、`wire.json`、`undo`、`controlled-undo-matmul_v1`。

| 独立部署 | 复核对象 | SHA-256 |
|---|---|---|
| `step36-6437cac-main-01` | `observations/dev-audit.json` | `2e42e0b232bfb80663d5fd981cbe13af660bc52c25cb99e7c84d9280357e28d6` |
| `step36-6437cac-public-01` | `observations/dev-audit.json` | `3aab9dc9d41335c6f6fe4b8ea5aadbb3756a2b52b1255c039b91170dd6e09d6e` |
| `step36-f5f837c-numeric-01` | `deployment.json` | `58f40f1c7146a17b1c28475369728c9de4f26b61eaab673c63b941688e8e4e82` |

本地 `results/engineering/hip-forge-qwen-v7v2/verification/` 保存 `step36-6437cac-hardware.json`（SHA-256 `fed6a9560e1a513476e444af5ab1fe964ffded6bd346c4379727bf81cf01ac0e`）及 `step36-6437cac-offline.json`（SHA-256 `6d37583a5c7d3b0e14d9ed3471c2a83d8a152b80cae7ee653fdedcead313d64b`）。Linux 1204 项通过，含 HIP 464 项，原 26 项失败集合未变。锁定文件无变动。20 项离线预检通过，未执行正式 Q08。

<a id="step35-47e26ed"></a>
### Step 3 定向守门 · 47e26ed 未通过

系统 `47e26ed7f67f228a06befdaee22059be0cd3c8e9`，Qwen3.8-Flash-Next，M、硬件规划、selective、d0。所有开发收据保持 `formal_performance_eligible=false`。未锁定 D，未启动 Step 4。下表按最终重载的完整调用统计。预算停止可以有正确交付，终验缺测不计零。搜索 token 含输入、正文与推理，不包括起点。卡号 4、5、6、7 分别绑定 PCI 0000:86:00.0、0000:b8:00.0、0000:bf:00.0、0000:9e:00.0。

| 题目 | 卡 | 已结算轮次 / 晋升 | 几何平均 / 最低 | ≥1.5× / <1× | 起点 / 搜索 token | 终验与门槛 |
|---|---:|---:|---:|---:|---:|---|
| MatMul+Bias+SiLU | 6 | 16 / 2 | 1.2750× / 0.1472× | 5 / 4 | 10553 / 215422 | 正确，主集未达 |
| MatMul | 4 | 4 / 3 | 缺测 | 缺测 | 10476 / 已知 29250 | 第 5 轮计时争用 |
| ReduceSum | 5 | 5 / 4 | 缺测 | 缺测 | 10563 / 已知 37544 | 第 6 轮配对未获准入 |
| Softmax | 7 | 5 / 5 | 3.1223× / 1.8672× | 10 / 0 | 10543 / 14568 | 通过 |
| GELU | 7 | 1 / 0 | 1.5035× / 0.8958× | 6 / 2 | 10033 / 15862 | 预算停止，C0 通过新题底线 |
| LogSoftmax | 5 | 未开始 | 缺测 | 缺测 | 已知 10391，另有未知 / 未启动 | B 双验通过，起点未闭账 |

**放行结论。** 五题首发自主 C0 通过。LogSoftmax 首稿缺共享存储复用同步，第二次请求超时，`unknown_usage=true`。B 独立验对及重载成功，初验最低 0.0706×、9 个 <0.5×。无目录两题只有 GELU 获得可审计搜索终验，不能认定 20/20 达标。4、5 号卡运行中被外部 vLLM 占用，显存约 93%–97%。两条中断轨迹逐轮核对已结算窗口、父版与账本，保留未结算请求成本。GELU 在任何生成请求前独立改绑 7 号卡，重新做安全包双验、校准、起点、搜索、重载与扩形。无跨 PCI 成绩合并。

**归因。** 融合题首次 FP16 舍入前已出现点积累加差异。循环轮转顺序仅作包内数值恢复，原 B 不变。真实搜索第 1 轮 FP16 数值失败，同分族第 10、16 轮切到 FP32，均未晋升。第 12、13 轮其他分族目录晋升。相对本次 P0 的完整调用比为 1.5873×。离线可识别旧 28 项冲突，新 27 次目录请求仍有 13 次违反联合约束，耗 64742 token、115.4 秒。另有重复、数值和槽位拒绝。bk 取 16、32 分别 11、16 次。GELU 原样槽位止损，五窗口挑战 0 次。已终验三题合格 Undo 0 项。无共同起点的新旧配对，不作因果估计。

**扩形。** 计划 82，完成 48，正确可计时 48，选定图双 spill 为零，零模型请求。已测 fast_1 为 40/48，fast_1.5 为 36/48。路由、C0、流式、数值恢复分别 22、23、2、1 次。Softmax 两个长行真实转流式，1.1005×、0.6616×。融合题 7/7 正确，两个 C0 分别 0.3235×、0.2478×，另一个几何在路由、C0、B 均超差后由数值恢复接管，只有 0.0503×。34 个缺测分属 MatMul、ReduceSum、RMSNorm、Add+ReLU、LogSoftmax。独立受控检查融合题、ReduceSum、Softmax 各 17 个几何均正确，绝不填补缺测。流式代码由评测端按合同图生成并核验，不计 Agent 改写。

**复核入口。** 服务器根目录 `/srv/hlk-learning/hip-forge-qwen-v7v2/`。前三个部署的 `observations/dev-audit.json` 分别绑定运行清单、账本、父版和封包，缺测与失败单列。按表中摘要核对。原始资料在各自的 `observations/q07`、`observations/expand`、`observations/check-*` 与 `temp/*.log`。

| 运行目录 | 复核对象 | SHA-256 |
|---|---|---|
| `step35-47e26ed-main-01` | 开发主集审计 | `fa0486638922c2ca45ab7f27e16d749b67021a79c88187221a991e1fd6607528` |
| `step35-47e26ed-public-01` | 无目录起点失败审计 | `0b3ab8217cea3fec2c212b6b8f46e41581b7fffe922745c905a30534a9080fdf` |
| `step35-47e26ed-public-pci7-01` | GELU 独立审计 | `e6f2e78df98967126d695cefa921af853bfeefc0e4f6723373075fa2ac008265` |
| `step31-313d6b8-probe-01` | 数值诊断 deployment.json | `edbef0eb03d94c0045dd522d5a99b85d6a9b2c8b91f588ebd95200b66039de41` |

本地 `results/engineering/hip-forge-qwen-v7v2/verification/` 保存 `step35-47e26ed-hardware.json`（SHA-256 `8ccb0010533669921cac438f1f7384fd749042ed87a3c661547d7a66f4f17dd3`）和 `step35-47e26ed-offline.json`（SHA-256 `93213a85676982260c9039325732298fcc284b338dc8e185fe0c3345e8abed87`）。Linux 1198 项通过，含 HIP 458 项，26 项原失败无新增。20 项离线预检涉及模拟盲集、父版与 PCI、K 权限、固定计划、封包篡改、账本及外部模型格式。正式 Q08 尚未执行。

<a id="step3-hardware"></a>
### Step 3 分级思考与硬件规划实卡复核

截至系统提交 `91dec3a`，本轮开发验收未通过。全部批次保持 `formal_performance_eligible=false`。六题和无目录两题最终返回的 8 个自主首稿均开思考。共 17 个 Judge 请求、59 个目录请求关闭思考，8 个槽位和 1 个协同核体请求开启思考，9 次均用到 8191 推理 token，未产生源码晋升。初版两次超时单列，用量未知。默认选择按动作分级，尚无证据证明源码环节开思考具有净收益。

| 实卡轨迹 | 完整调用几何平均 | ≥1.5× | <1× | 搜索 token | 扩形正确数 | 扩形 <1× |
|---|---:|---:|---:|---:|---:|---:|
| MatMul 同起点 Off 回归 | 1.9723× | 8 | 1 | 150211 | 7/7 | 4 |
| Softmax | 3.3137× | 10 | 0 | 14310 | 7/7 | 1 |
| MatMul+Bias+SiLU | 0.5681× | 2 | 8 | 198028 | 6/7 | 5 |
| RMSNorm | 8.0109× | 10 | 0 | 44892 | 7/7 | 0 |
| LayerNorm | 2.9506× | 9 | 0 | 48152 | 7/7 | 1 |
| Add+ReLU 重验 | 4.2950× | 10 | 0 | 25549 | 6/6 | 0 |
| SiLU | 3.6333× | 10 | 0 | 18660 | 6/6 | 0 |
| GELU 预算停止后终验 | 1.5276× | 6 | 2 | 15629 | 7/7 | 1 |
| LogSoftmax 重验 | 1.6848× | 7 | 0 | 27983 | 7/7 | 2 |

每条主面板 10 个形状。新六题 C0 与搜索分别耗用 57596、349591 token，新两题分别为 18303、43612。未含两次超时未知用量、MatMul 回归、握手及受控验证。不得将这个跨版本覆盖表当作同版十题成绩。原始回执按下列相对目录定位。

- `step3-7623b62-01` 执行 MatMul 同卡确认及未测六题。MatMul 的 24 个含修复目录提案中 11 个选到深度 32。融合题有 11 次布局与算术路径冲突、9 次预取资源超限。Add+ReLU 首次超时，B 正确重载，账单未知。Softmax 三次遮蔽回放耗用 11148 token，原输入重复决策有变化。
- `step3-7623b62-public-01` 缺设备映射，`step3-99a4275-public-02` 缺基础用例。修复部署后 `step3-42fe197-public-03` 通过安全包核验，LogSoftmax 生成 300 秒超时，B 恢复但用量未知。所有初始记录保留。按[新时限](../../tasks/plan.md#hip-forge-closeout)等额重分配，未追加总时长。
- `step3-91dec3a-stage-03` 重验 Add+ReLU，`step3-91dec3a-public-04` 验两道公开任务。GELU 自主协同改写实测 5 窗口，3 个增益、4 个损失、1 个不稳，拒绝晋升。第二次仅调度，预算不足未派发模型。LogSoftmax 两次槽位编辑均生成重复设备代码。另见 `observations/controlled-joint` 和 `temp/controlled-joint.py` 的独立验证。只开放启动与核体协同改写，2 次请求、16938 token，启动和设备代码均有变化，5 窗口证实 4 个形状损失，未晋升，不回写搜索。
- `step3-75549ad-expand-01` 只读扩形 MatMul 回归包及 Step 1 的三个旧 Off 包。ReduceSum、SwiGLU、Residual+RMSNorm 均 7/7 正确，负加速各 2、0、1 个。其余题扩形随各自搜索同 PCI 运行。合计 81/82 正确，17 个已计时形状低于 1×。融合题 1024×2048×2048 上 C0、B 均有两个误差越界，首处误差 0.005859375 超过阈值 0.005046844482421875，该形状未计时。LogSoftmax 最低 0.0106×，长归约回退只能证明数值正确，不能保证速度。

本地核验摘要与运行端 `step3-7623b62-01/temp/step3-hardware-91dec3a.json` 一致。下表按原路径保留旧试点与历次测量。

[实施方案](../../tasks/plan.md#hip-forge-silicon-steps)。服务器目录相对 `/srv/hlk-learning/hip-forge-qwen-v7v2/`，本地复核 JSON 相对 `results/engineering/hip-forge-qwen-v7v2/verification/`。每次以各自的部署清单和实际 PCI 为准。完整请求、源码包和输入留在运行端。

| 阶段 | 运行端证据 | 本地核验摘要及 SHA-256 |
|---|---|---|
| Step 3 逐项复核 | 上述各批次的 observations、temp 与 deployment.json | `step3-hardware-91dec3a.json` · `05d9c00fda9d8d1980f027ad9af2d3b36c7816c98f32717ad4126c0e60b9395b` |
| Q08 负例与外部协议夹具 | 本地离线，无真实盲集、无外网请求 | `step3-75549ad-offline.json` · `09869254bf0c463975882967fad38ca78c206205200179b63671ef005e95ffd1` |
| Step 1 试点，开发数据 | `step1-005c6a4-01/observations/q07`，中止标记在批次 `temp/interruption-matmul_v1-d0-HW-on.json` | `step1-005c6a4-01.json` · `b04e4679db5a01a1f81816eb3b97d2eaf9a436f5efb2cc29c487c2c15d65f36e` |
| Q01 修复后审计通过 | `q01check-cbf074942/observations/q01/` | `q01-cbf074942.json` · `55909db545bb79c7a7b8c6096825a39789b81c5b5588b215a4f40b23f7eb1e92` |
| Q02 首批含 ReduceSum 失败 | `safe-04309171e/observations/q02/`，MatMul 另见同级 `q02_matmul/` | 以各题 `verification.json` 和 `initial/eval_receipt.json` 回溯 |
| Q02 十题同版双次通过 | `safe2-a1d9108eb/observations/q02/` | `q02-a1d9108eb.json` · `f7dacaa3f7213c175c1d9baf77e0abe10eefa82af73d36e935a4fbe88b5a87f6` |
| Q03 首次生成配对 | `start-b57e9b3a1/observations/q03*` | `q03-b57e9b3a1.json` · `9bec41ddaf4c1f9c87c2c5d2f78fe2a203fcad3fdb27bd243bd9fd77a7b5494f` |
| Q03 修订后十题配对 | `gen2-61ad273ae/observations/q03-modes/` | `q03-61ad273ae.json` · `bb7d59aaeb50419a468ed146e299d2f80168ac5509823fe0c9f523bd75b59565` |
| Q04 五窗口受控对照 | `windows-b25fbe6dc/observations/q04/softmax/` | `q04-b25fbe6dc.json` · `34df9e0d02ace3b0220ca512984d2570c573d8df11bb50ab0bcbae9ee8151dbf` |
| Q05 受控拆分并回滚 | `route-308e44211/observations/q05/softmax/` | `q05-308e44211.json` · `e8d20204dc546b83dbccc93756fa7c18a4fd44851b500a2345d140b3de00c491` |
| Q06 选组与预算保护 | `sched2-a6c80b963/observations/q06/softmax/` | `q06-a6c80b963.json` · `8486c5824bde5ea9d85f81096b47a0e7a439c694f816102c698dd0743b497873` |
| Q06a 历史请求重放 | `roles-0ac726e2d/repo/agent/hip_forge_roles.py` | `q06a-replay-0ac726e2d.json` · `667605ca4941543b3a61898d864b95c42c5d52a859400861a43d9686430c02be` |
| Q06a K 同源交接 | `roles-0ac726e2d/observations/q06a/softmax` | `q06a-0ac726e2d.json` · `ead78a27f9fe40196ce289f13e62a349f022a5a929185584b07ea97e006ed5e1` |
| Q06b 首次 add | `channels-cc52de68c/observations/q06b/add` | `q06b-cc52de68c-add.json` · `6734886e884c8fbe4ba2795a6597e498347358a63ae615c57eb2331a531e0822` |
| Q06b 首次 silu | `channels-cc52de68c/observations/q06b/silu` | `q06b-cc52de68c-silu.json` · `42d4095858630dd88ba3542ae4d92638caab700fc6c048f7b0a4422fc2ef0d72` |
| Q06b 首次 fused | `channels-cc52de68c/observations/q06b/fused` | `q06b-cc52de68c-fused.json` · `2f106f00949de800dc5ff6130b4f883241b396111a712421a15960048e0745ce` |
| Q06b 复测 add | `channel2-330805ffc/observations/q06b/add` | `q06b-330805ffc-add.json` · `a69a5ef77740bf6438709fd4c229644372f7f037859710cbf9691c8cada0db47` |
| Q06b 复测 silu | `channel2-330805ffc/observations/q06b/silu` | `q06b-330805ffc-silu.json` · `568a1a9959d1fd025df0ee83783b4d625d2efceee8c63dc17c05b387aa031fca` |
| Q06b 复测 softmax | `channel2-330805ffc/observations/q06b/softmax` | `q06b-330805ffc-softmax.json` · `32a5c17c9199c36c53be7aa9eef5ace715aa8c1675e12b9ac8943975cdde7489` |
| Q06b 复测 fused | `channel2-330805ffc/observations/q06b-matrix/fused` | `q06b-330805ffc-fused.json` · `2407beec17f2c89f4c55ae1a6f2aa1265b65da6bd9ac3579dc96db4627f7dbd3` |
| Q06c 受控撤销 | `mechanism-cc8be7fd6/observations/q06c/add` | `q06c-cc8be7fd6.json` · `64b89492f43ae2db921fbc74ffea5b8422cd63ec15a741f8ac2c3d7ba6823229` |
| Q06 数值、反馈 reduce | `feedback-dfe90e8b8/observations/q06d/reduce` | `q06d-dfe90e8b8.json` · `1ff45ef597c81ac8be4f9f6766b7e40dfacfd90ab556bb37315c56ec71f661bc` |
| Q06 数值、反馈 fused | `feedback-dfe90e8b8/observations/q06d/fused` | `q06d-dfe90e8b8-fused.json` · `3246ce1f8279f00bcc9c0750ecabcb74d473bd191229516d687bd592e83dee6f` |
| Q06 数值、反馈 softmax | `feedback-dfe90e8b8/observations/q06d/softmax` | `q06d-dfe90e8b8-softmax.json` · `d76b6333c4938a1070569dd7b57909b2bdd35de5d523d8889e5b91ded2bddc5f` |
| Q06 M/K/F 权限 | `locked-a0bad6671/observations/permissions` | `permissions-a0bad6671.json` · `e1eba4353397bb3767fb809b20ab407d2a9075107331175f5566d7a31a648483` |
| Q06 构件验收 | `layout-d95a42e06/observations/layout` | `catalog-d95a42e06.json` · `5c5eb4ecdeab3ffe5c0e6f70c803707a194acabf3debd5366216354f8232c272` |
| Q07 同卡复测 v7(v2) | `reference-0d0fb78fc/observations/v7-{first,next}` | `v7-0d0fb78fc.json` · `58f63be41eae56a7cb649f05b32a6bc769534293da0d3ff3517d75618d45caea` |
| Q07 首轮计费试点 | `pilot-904989286/observations/cal-{first,cost,matrix}` | `cal-904989286.json` · `9bf72fced620927e7e9d10df2a85a2098b1e26c9c155cfa2b9bf43a17ef8d6c2` |
| Q07 ReduceSum 数值复测 | `calnum-2af3a25e4/observations/cal-cost` | `calnum-2af3a25e4.json` · `281ca368904ccce6ec35826b09d5439a7fb5472e1f0fd85d99b83b6dbdfd17e5` |
| Q07 同图漂移单独复核 | `pilot-904989286/observations/recheck-add` | `guard-5c1ed17b1.json` · `1e8bd77241404617c68af5ecba3847d777cb4c6d57882127f657028962dec11a` |
| Q07 行归约与截断 | `calrow-f3251a74c/observations/cal-row` | `calrow-f3251a74c.json` · `0995d9ee1192a5969f70ba546b50adcea0088025c8435b1e1dfb6e213d2736c4` |
| Q07 已知用量截断重启 | `calbound-3e498fce5/observations/cal-bound` | `calbound-3e498fce5.json` · `afa2002e328a52e0581c3c979bfc86d5efd0ddafb08dcf41a15bd7d9add96e15` |
| Q07 限制无关说明后复测 | `cohort-015d34298/observations/cal-last` | `cal-015d34298.json` · `7261ce15c14f59cd9d588a75887d447f35e17f6bb8f16a40674091db84200929` |
| Q07 配对部署 v7(v2) 重载 | `cohort-015d34298/observations/v7-{retest,other}` | `v7-015d34298.json` · `217c4379cbbb09245e5374023f227765c22256080374abb34ed15da4cc4e9975` |
| Q07 逐样本复算含绝对微秒 | `cohort-015d34298/observations/v7-{retest,other}` | `times-v7-015d34298.json` · `742d881b27f07ce43621ac26fd48af85fbee33723ebafa577bbff7a3923c28da` |
| Q07a 四题三次抽样初版 | `cohort-015d34298/observations/q07/*-origin` | `orig4-015d34298.json` · `d46a7663eb14ad22c39906a74396b35c9cb2b3aa2ce4704e92f14abf3f258211` |
| Q07a 归约精度与执行段复核 | `cohort-015d34298/observations/q07-precision/reduce-origin-and-v7.json` | `precision-v7-015d34298.json` · `bcb8fc73943e5fc9f7b27302c1e71acdc53e3d165c0ccd7f03d60c9e754308d1` |
| Q07a 独立计划生成小试，无算子测量 | `cohort-015d34298/observations/q07-checks/plan-*` | `plans-e27be6729.json` · `2230b95b6c4c6144b546786c386c1fd3fc35fbf4dd4e861c027ab924b41b0f21` |
| ReduceSum 分位累加离线检查与两次 DTK 编译，未计时 | `numeric-b34e8ab38/observations/checks/bounded-compiler/` | `bounded-compiler-b34e8ab38.json` · `a8a4070fa1ca9f90a0cdc20c49b3fae2868a079fa1831851a4a982eb0c81ec47` |
| 前 11 条完整搜索记录的重复提案与实付成本 | `cohort-015d34298/observations/q07-repetition/initial-eleven.json` | `repeat-initial-015d34298.json` · `64c4358225584944fe053a0ae736912174517116f6beb2a7f9d38bbc1d7d3eff` |
| 两道矩阵题第一次 M/K 的 70 份物化源码静态回放 | `cohort-015d34298/observations/q07-repetition/coverage-matrices.json` | `coverage-check-015d34298.json` · `2c6d03e6536fbe2b374f2779aeef9db3370e94a955a3b7be52246d7e569b3c11` |
| 首 27 份回执逐候选与实际路由对齐检查 | `cohort-015d34298/observations/q07-safety/audit-d5f5279ca72c/` | `alignment-initial-015d34298.json` · `be3c6b146c38d3e6da3653611f3c7dd3cdf7c88101198699bee3c2c8e9fe5b7a` |
| 前 11 条轨迹的 37 个修复请求离线验证 | `cohort-015d34298/observations/q07-repetition/repair-policy.json` | `repair-policy-015d34298.json` · `6cc932ea9bdeb658a067fce1b934c13f201418d62b71aba6600ac76c59b496ae` |
| 硬件规划器与 M2 同卡同 C0 对照，四题三起点，12 对均终验，旧试跑分区保留，仅开发观测 | `hwconverge-5a2d40f03/observations/` | `hwconverge-5a2d40f03.json` · `e61b51233f55c180ae81ea14f3ac3a54c24c8d5e1c7ff9570b9d10885984f24b` |
| 硬件联合选路、局部改写与拆分优先，四题三起点同卡同 C0，12 对均终验，仅开发观测 | `hwroutes-bde57f594/observations/` | `hwroutes-bde57f594.json` · `fbe7a6550f7bf3cf355a85e5ab196d5754143de1cc1d3606319f643d217fbfa2` |

<a id="hip-forge-rmsnorm-card"></a>
## 2026-12-31 HIP-Forge Q01 与 Q02 单题实卡

[RMSNorm 小试](../../tasks/plan.md#hip-forge-rmsnorm-card)与[安全包验收](../../tasks/plan.md#hip-forge-q02-safe)仅供开发复核。原始材料位于 dcu-hlk 的 `/srv/hlk-learning/hip-forge-qwen-v7v2/`，下表路径相对此目录。各部署的 `deployment.json` 记录 Git 提交及逐文件摘要，各验收目录有独立 `device-selection.json`。

| 观察 | 原始回执 | SHA-256 |
|---|---|---|
| Q01 自主生成失败 | `verify-816d442/observations/q01/rmsnorm/trajectory.json` | `1663a1eb3baeb9faea98324dcc8586afb47dd6a10c4a9dc98df4bc4a8daba1ba` |
| Q02 首次单卡检查拒绝 | `verify-816d442/observations/q02/rmsnorm/verification.json` | `8410c29d652290cbadad42cc51395773ff82eb266c8a1b33e9966c80e464efa5` |
| Q02 修复后两次通过 | `verify-35eab1f/observations/q02/rmsnorm/verification.json` | `557438f3f760901f4fc70c89350afc0ceacafee6377e3741831a0dad52948344` |

Q02 两份 `report.json` 分别位于 `verify-35eab1f/repo/reports/evaluations/20261231_195618_487088_ef34f5/` 和 `verify-35eab1f/repo/reports/evaluations/20261231_195630_638365_a0390f/`。报告摘要可从验收回执核对。本地脱敏汇总位于 `results/engineering/hip-forge-qwen-v7v2/verification/rmsnorm_v1-20261231T194351.json`，SHA-256 为 `caa10c70171413b06a0733d76d56297ed79e407a0abc49347a412808d310711a`。完整对话、输入、二进制和本地运行产物均不入库。此次无正式性能证据。

## HIP-Forge v7 双模型核心槽位实证

[仓库内 v7 证据包](hip_v7_core_slots_20261226/README.md)保存了当前主线 24 组 BW1000 开发运行的脱敏原始摘要，包括每组的 `campaign_plan.json`、`trajectory.json`、`audit.json` 和 `device-selection.json`。覆盖 Qwen3.8 与 `gpt-6.2-sol` 的 10 组 `prior` 运行，以及两个算子的 4 组 `single` 对照。包内 `summary.json` 汇总运行身份、设备选择、收益、成本账本和 Holdout 路由，`manifest.sha256` 提供文件摘要。

该证据包的结果均保持 `formal_performance_eligible=false`。它支持 v7 开发结果的审阅和收据复核。仓库中的 [paired-agent-freeze-v1.json](../../configs/paired_agent_freeze_v1.json) 是先前登记的三任务四臂配对研究冻结协议，尚未执行。当前没有单独登记一份针对 v7 双模型 24 组结果的正式多窗口冻结协议。包内没有 hsaco、原始 CSV 计时窗口或完整 BW1000 环境，外部复现仍需按适用协议准备设备和依赖。

## 双起点与连续继承配对小试

[实验判断](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#双-g0-和连续继承的同卡对照)与[逐组 CSV](多算子优化平台/engineering_workflow/operator_skills/all_v2/paired-agent-01.csv)。模型首轮共享、相同候选复用计时。CSV 每行 wall1–3 是同一对候选三个进程的加速比，same 表示同方案，1 为恒等值。reopen 是事后分支，contrast 是定向配对。seed 是公开的模型采样编号。CSV SHA-256 为 `5579add68559676a78a11b6d30705e0948402765d277d4b2122bd962436583c1`。

原始归档在 dcu-hlk 的 `/srv/shaowenjie-storage/hlk/results/engineering/operator_skills/paired-agent-01/`，保留 `base.tar`、`regression.tar`、`pilot/`、`src/` 及 `pilot-evidence.tar.gz`。证据包 SHA-256 为 `246b426d7bf4ae0a0ec34c137919265274cf3ea32f33abfb655cc7d7ef08c076`，含旧输入源码 original_ln.py、原始回执、预登记、失败记录、执行脚本和生成 HIP。不要覆盖此目录。在仓库检出下，指定已解包的 pilot 目录和未占用的 CSV 路径执行：

```bash
python -B analysis/paired_agent_audit.py "$EXTRACTED/pilot" "$EXTRACTED/verified-again.csv"
```

复算程序针对本次归档校验三窗、模型响应、编译源、输入、正确性和晋升。重做实验须在 BW1000 独立工作目录准备相同 Git 基线的 runner、agent、optimization、env/device_mapping.json、configs、三项 tasks、MatMul 与 ReduceSum 内核、归档 src/original_ln.py 和 4022132 的两个 scripts/paired_agent_*.py。激活固定环境，对接共享模型准入锁和物理卡锁，取消预绑定库和设备可见性，先执行 runner.device_pool 八卡扫描。设置 PAIR_OUT 为新证据目录，PAIR_PCI 为选出的 PCI，执行 `python -B -m scripts.paired_agent_pilot`。旧轨迹只读用离线复算入口。实时模型结果可能变化。

本次 30 个工作进程都绑定 runtime 4，PCI 0000:86:00.0。1,128 项数值及生命周期检查含重复。主任务按 FP16-dev-v1 各八形状检查共用父路径，改动只编译目标几何。另测 LayerNorm、MatMul D01 和 ReduceSum D01、D04 作开发回归。首次 confirm 将 PyTorch 对 MMAC 误分到 LayerNorm，三个进程各留一项调度异常，未得到这项时间。修正按候选分派后 reference 仅补足缺失的 PyTorch 对照并执行回归。以 reviewed.json 和三窗原始数据为准。所有结果均属开发小试。

后续冻结协议见 [paired-agent-freeze-v1.json](多算子优化平台/engineering_workflow/operator_skills/all_v2/paired-agent-freeze-v1.json)，协议已冻结但尚未派发新的模型或设备试次。当前开发候选封存清单见 [development-freeze-v1.json](多算子优化平台/engineering_workflow/operator_skills/all_v2/development-freeze-v1.json)。清单明确保留窗口 2 的 99/100 原始事件，并把官方镜像、设备包、source-bundle 和正式发布入口列为阻塞门禁。

配对实验的独立留出注册表为 [paired_agent_holdout_v1.json](../../configs/paired_agent_holdout_v1.json)，执行前 readiness 为 [paired-agent-holdout-readiness-v1.json](多算子优化平台/engineering_workflow/operator_skills/all_v2/paired-agent-holdout-readiness-v1.json)。readiness 已通过真实 `TaskAdapter` 计算三个任务的 task hash，状态是 `ready_for_server_input_materialization`，尚未发送模型请求或启动设备运行。

BW1000 隔离 overlay 已物化三项保存输入，归档记录为 [paired-agent-holdout-materialization-v1.json](多算子优化平台/engineering_workflow/operator_skills/all_v2/paired-agent-holdout-materialization-v1.json)。输入归档 SHA-256 和三个 manifest SHA-256 已登记，仍未进行设备编译、A/A 或模型派发。

输入物化后已在同一 PCI 完成三个 G0 和六个 A/A 报告，见 [paired-agent-holdout-baseline-aa-v1.json](多算子优化平台/engineering_workflow/operator_skills/all_v2/paired-agent-holdout-baseline-aa-v1.json)。该证据只支持合同、正确性和噪声校准，不支持 Agent 归因或正式性能冻结。

## 三轮探索与整版复测

[十五起点及共享首稿](多算子优化平台/engineering_workflow/operator_skills/all_v2/exploration-study.csv)由 `analysis.study_results` 从 study-01 的全部原始证据复算。15 个起点及 6 对共享续写全部完成，无缺测，主要判据 2/15、共享首稿 0/6。每题三个不同 G0 在目标形状采用同一共同计算图，泛化结论受此限制。[分析和停止结论](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#十五起点与共享首稿复核)。CSV 的 SHA-256 为 `84c00fbda883c1be6e1fde9c9524de49b4f01b5df6f631f90c6372fc4a26d70f`。

[六窗 100 项](多算子优化平台/engineering_workflow/operator_skills/all_v2/exploration-six.csv)由 combined-02 复算。[迁移首测](多算子优化平台/engineering_workflow/operator_skills/all_v2/transfer-first.csv)保留数值失败。[迁移修复后复测](多算子优化平台/engineering_workflow/operator_skills/all_v2/transfer-corrected.csv)来自 transfer-on-9e，清单与中断的 transfer-03 字节一致，50 项全部从头实测。三份 CSV 均已核对服务器原件 SHA-256。

服务器隔离工程 `/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/reduce-sum-v2/shape-search/results/matrix-exploration/`。原始响应、编译日志、设备包回执和全部失败记录保留在服务器。[结果解释](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#分轮提案与归因实测)。

- `development-01`、`development-02` 由 `analysis.exploration_gate` 复算。原版搜索代码存于前者的 `code/`。第二批使用 392ee6d 的分轮协议。`rounds-02/fused-tail/result.json` 是后续版本对第一轮的独立复核。
- `split-01`、`epilogue-01` 是两次发射诊断。按核活动合计解释，完整调用决定去留。
- `confirmed-tail`、`combined-01`、`combined-02` 各有独立 release.json。六窗只按同一目录、同一物理卡的报告复算。前两版的 acceptance.csv 已验证。
- `transfer-02` 首测保留失败证据及原迁移程序。`transfer-03` 同面板修复复测。使用 `analysis.holdout` 从原始采样核对。两批均不属于导师封存评价。
- `study-01/plan.json` 固定 15 个生成请求身份、组顺序、预算、共享首稿和判据。各起点的原始 G0 与共同计算框架分列，同图计零增益。
- `g0-guidance-pilot/` 保存[生成与交接小试](../../tasks/plan.md#bw1000-小试结果)。`plan.json`、`replay.json`、`contract/result.json`、`simple/result.json` 的 SHA-256 前 12 位依次为 `f94b5b6dbcb1`、`9fe07f4ac1ac`、`0a3070ba33bc`、`2fd074a187e2`。回放覆盖 15 份历史 G0，另有两份新生成的 MatMul G0。同图后停止，未新增多轮结果。

本仓库以保留毕业设计的实验摘要、协议及可复核的工程输入。原始记录继续在现有归档中维护；本索引不改变实验资格或数值版本。

| 材料 | 既有维护位置 | GitHub 范围 |
|---|---|---|
| 2026-12-15 M04 单核探索 | 服务器 shape-search/results/matrix-exploration 下 replay.json、probes3、paths1、fringe1、agent1、agent-repair、agent-branch。后五项 result.json 的 SHA-256 前 12 位依次为 b6d48053a910、430f0d7e9097、c947edeca94b、235297bbd421、46ed479ca2d6。probes1、probes2 保留目标上下文与反汇编工具错误记录。 | [实测与限制](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#m04-单核探索)。源码见 a4d9044、f852c13、bbd4f84。早期版本按 Git 字节与服务器归档核对，不从后续版本覆盖历史回执。 |
| 2026-12-15 矩阵三形状增量试验 | 本地 [matrix.csv](多算子优化平台/engineering_workflow/operator_skills/all_v2/matrix.csv) SHA-256 为 `0eb39369b98a22b8fedf566ab0d3e06c2ceb995e0184dfc8e35250048d17de81`。 | [结论与口径](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#三个矩阵形状的增量试验)。服务器 shape-search/results 下 matrix-sweep、matrix-feedback、matrix-joint，原始回执保留。 |
| 2026-12-15 矩阵恢复与 L04 合并 | 本地 [recovery.csv](多算子优化平台/engineering_workflow/operator_skills/all_v2/recovery.csv) SHA-256 为 `84e99ffc6406ee936bdba1d6e1dcaf92092428270be648e54489dfdb0ff3d623`，[confirmation.csv](多算子优化平台/engineering_workflow/operator_skills/all_v2/confirmation.csv) 为 `6525a911a5d0f1e456e1f50b45285082be60e5d961d96c2d82da9b2b294fcb07`。 | [实测分析](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#历史分支恢复与融合-l04-试验)。服务器 shape-search/results 下 body-recovery/paired/0000_9e_00.0、body-diagnostic 下 tall、compact、confirm 与 frozen。原始证据留服务器，旧代码字节见 body-recovery/code-history。 |
| 2026-12-15 合并版六窗验收 | 本地 [acceptance.csv](多算子优化平台/engineering_workflow/operator_skills/all_v2/acceptance.csv) SHA-256 为 `f16174b60d3649f3012beb24726f55db3f8a37e0f467dc54485ce1e9cd3529ba`，[acceptance-evidence.tar.gz](多算子优化平台/engineering_workflow/operator_skills/all_v2/acceptance-evidence.tar.gz) 为 `eac50e931c5af129c885900c01c02a5aa720a9e9074da14e0cf6adb4fb48f87d`。 | [复测分析](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#合并版六窗验收)。服务器 shape-search/results/body-acceptance/pci-0000_bf_00.0。 |
| 2026-12-15 核体改写实卡验证 | 本地 [body.csv](多算子优化平台/engineering_workflow/operator_skills/all_v2/body.csv) SHA-256 为 `7595b83eb5942eb27b32c2c6e6ab0e6f58494c12c6e7ad8c194fee98226987e4`，[body-evidence.tar.gz](多算子优化平台/engineering_workflow/operator_skills/all_v2/body-evidence.tar.gz) 为 `d3153fd904796936aeca203240e4c34e3c8431312c9e687bdebf9f5ef1f6a14c`。 | [五项同卡复测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#五个目标的同卡复测)，服务器 shape-search/results/body-search/pci-0000_bf_00.0。 |
| 2026-12-15 首批受限源码提案 | 本地 [body-proposals.tar.gz](多算子优化平台/engineering_workflow/operator_skills/all_v2/body-proposals.tar.gz) SHA-256 为 `cdcc0b0cc368d519e4309a09c20d997a0653be1142bf1bcd2ce4065f63fdc371`，含 14 份真实请求、原始候选、25 次八卡准入记录。 | [首批改写与断点](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#首批模型改写与断点)已登记。仅源码和 CPU 诊断。 |
| 2026-12-15 十算子源码对照 | 本地 [source-comparison.html](多算子优化平台/engineering_workflow/operator_skills/all_v2/source-comparison.html)，SHA-256 为 `f458254c3b468720460a91c7f288698d2725dcd341606be214ee268c8b613db6`。原始字节、来源地址、候选 ID 或上游版本和逐份摘要内嵌，可导出。 | [源码差距与实施次序](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#从调度选择到核体改写)入库。页面和公开源码快照仅本地保留，性能来自历史主测。 |
| 2026-12-15 继承优化及反馈对照 | 本地 `多算子优化平台/engineering_workflow/operator_skills/all_v2/`。inherited.csv SHA-256 为 `904e95e7f24d624380cd4749946e5b90e1a1449b907367f59fc9e0de6195e92a`。inherited-evidence.tar.gz 为 `5ecee3311511b03964991ed3a027367ca21f2f36b61d7860582707d8693ee7bc`。设备包、受控试验和回执依赖保留于服务器 shape-search，原始归档共 2786 项。 | [三组对照、主动探索和迁移](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#继承最优版本的三组对照)，主测 100 项和额外验证分开。 |
| 2026-12-15 同 G0 调度消融 | 本地 `多算子优化平台/engineering_workflow/operator_skills/all_v2/`。schedules.csv SHA-256 为 `d428b1e14b8a35efe64da2495471f426c897a5f4c66619a100dec31ef283bfa3`。schedule-evidence.tar.gz 为 `38e907d9f84292a5493e9bbff47c67c5544cf47a56e76194ba069e8e95a49516`。服务器 shape-search/results/paired-schedules 和 results/schedule-probe 保留设备包引用、模型动作、预检和独立复核。 | [逐形状调度与自主性对照](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#逐形状调度与自主性对照)与代码入库，CSV 和运行记录留在本地。 |
| 2026-12-15 十算子 BW1000 完整复测 | 本地 `多算子优化平台/engineering_workflow/operator_skills/all_v2/`。full.csv SHA-256 为 `f9b99a1cfd800b509044834dc02864202216cd9b65ec92ec3582d33e5deb0eb8`。full-v2-evidence.tar.gz 为 `df5301fd8a052169fcda157bebcb52ca2ca0e410a9929f57b053cbc020f2222a`。原始运行留在服务器 shape-search/results/all-v2。 | [十题结果及独立 MMAC 对照](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#十算子完整开发复测)与复算入口，原始材料不入库。 |
| 2026-12-15 跨列宽配对 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/reduce-crosswidth-device-evidence.tar.gz`，SHA-256 `70a906fd2fa35d6c2133ea42a93d863d3dc146b565f1bb9f972d265d4b6d2fca` | [迁移与留出](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-跨列宽及误差归因)。回退图复核在十算子归档内。 |
| ReduceSum 跨列宽离线诊断 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/reduce-crosswidth-offline-evidence.tar.gz`，SHA-256 `0f80059061f44455e70afb4f6762efc3af6e279c33d894c8d9af27a5a0f91cf2` | [编译观察、回放和误差归因](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-跨列宽及误差归因)，无新增实卡性能结论。 |
| ReduceSum 新 G0 泛化复测，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/`，服务器原 shape-search 下 `results/reduce-general/` | [完整复测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-新源码与扩展行数复测)。本地 `reduce-general-evidence.tar.gz` SHA-256 为 `15f09b80bbe0d92e7d1159a0839f0c5a214474674d7c7398323e6cd23f78cfd5`，`reduce-general-summary.json` 为 `bb5a7460a87e0f5b5e77876b065c08f94e656fa83c5bdc671bb29f93cdd9c56f`。 |
| ReduceSum L04 保序归约，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/`，服务器原 shape-search 下 `results/reduce-order/` | [实测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-l04-保序归约)。本地 `reduce-order-evidence.tar.gz` SHA-256 为 `9958c487485493e82a3c2f58ff76cdf2dad4892a1ef2b3c3c9cb45665a5a6b9b`，`reduce-order-summary.json` 为 `4fda7d27dd32c0e6eaa4eec34595246f4d158d692d092698309fdc462518c756`。 |
| ReduceSum V3，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/`，服务器原 shape-search 下 `results/reduce-v3/` | [实测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-v3-硬件诊断与组合搜索)。本地 `reduce-v3-evidence.tar.gz` SHA-256 为 `b65416a0b14ad2d22af4e59b278e60a442890aba9d2db869ad66ca5baadada7a`，`reduce-v3-summary.json` 为 `5db972d9ad2ded04b50df9275497f09360f4ec79bc3d1e16ab8f0af9592860f6`。 |
| ReduceSum 精简反馈，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/`，服务器同逐形状先导目录下 `results/reduce-adaptive/` | [完整复测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-精简反馈与机制切换)。本地 `reduce-adaptive-evidence.tar.gz` SHA-256 为 `e3834adc480ac9cbfd0abf676eca560a458daa82b248271dde7c11893374faca`，`reduce-adaptive-summary.json` 为 `3d4fdddaaf2c2ab589a0334ff3b78c4c5f01f1cc3dd13d697a74ba3ef545f039`。 |
| ReduceSum 新生成起点，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/`，服务器同逐形状先导目录下 `results/reduce-endpoint/` | [完整复测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-新生成起点完整复测)。本地 `reduce-retest-evidence.tar.gz` SHA-256 为 `7aa3b1d0b46fca60ce6fd8235564a644ec6b16f39f149013203f5098ea4c6e96`，`reduce-retest-summary.json` 为 `2a4bdfc0c07ccc9005e7f5d1a0bbb072d1576e81686c09fb6e93b7148c917e8f`。 |
| ReduceSum 三分支，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/`，服务器同逐形状先导目录下 `results/launch-study/wide/` | [实测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-三分支与模型对照)。本地 `prepared-wide-evidence.tar.gz` SHA-256 为 `3c91856b02bb166bef8a9d6bc046909b4eb93d86c8af56b3527c9c6835d54384`，`prepared-wide-summary.json` 为 `9324c1a43ff3330d44d3554df31079198535a7efb2f9a4f82c67e4ea1ba41e52`。 |
| ReduceSum 启动路径与双行组合，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/`，服务器同逐形状先导目录下 `results/launch-study/` | [实测](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-启动路径与双行组合实测)。本地 `reduce-launch-evidence.tar.gz` SHA-256 为 `cd6538ea530536abc20ae5aa8bc870a200f844b95efea7892e6200f92b6c9d2e`，`reduce-launch-summary.json` 为 `b9ba6c10b78178c407f6da0c5c1530d49de7575b4f1bc1518b72dc2e193d9ff9`。保留准入、编译、诊断、配对与回归记录。 |
| ReduceSum 宽行有限搜索，2026-12-14 | 与下方逐形状先导共用本地和服务器的 `reduce_sum_v2/shape-search/` 归档入口，服务器目录为 `reduce-sum-v2/shape-search/` | [实测与复核](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-宽行搜索与调用成本实测)。本地 `reduce-width-evidence.tar.gz` SHA-256 为 `73342281433458958d3ab8930d36533bbc66baae685931e8079903748286ea41`，`reduce-width-summary.json` 为 `bc35842395a0d35792a49b9c63bbdc1f21c03f863ea8dee8654e7b4e2d54b457`。保留三批尝试、模型回执、设备包、检查和配对报告。 |
| ReduceSum 调用成本，2026-12-14 | 同上，服务器过程文件在 `temp/call-cost/` | 本地 `reduce-call-cost-evidence.tar.gz` SHA-256 为 `f673bc0ffc9608af1226786447ebaf46fcc7f2f06bf88f448521751dda8491d9`，`reduce-call-cost-summary.json` 为 `b9e0153e8f857b27d853de5a79f80216897e790be1d73b188e4fe0cd6ca0042b`。第 1 次编译包格式被拒，解包 gfx936 ELF 后第 2–4 次完成。摘要各对数值为 wall 中位数和相对四分位距，拷贝为 GB/s 和相对四分位距。只作诊断。 |
| ReduceSum 逐形状搜索先导，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/shape-search/`，服务器 `/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/reduce-sum-v2/shape-search/` | [逐形状结果](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md#reducesum-逐形状选择先导实测)。`shape-search-evidence.tar.gz` SHA-256 为 `f42c39b9f26604da81fd460238c1c7b073908ab0cab5a32d807321329ec84170`，`shape-search-summary.json` 为 `5228eea4dcd08eef5ed059d22dd813a8c79134fb6c2f4d7116cddc68de7dc159`。包省略原始数据集、隐藏检查目录及大体积跟踪文件，原件留服务器。 |
| ReduceSum v2 新生成及多轮闭环，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/` 和服务器 `/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/reduce-sum-v2/` 同名子目录 | [结果及限制](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md)。generated-closed-loop 首次失败包及摘要 SHA-256 分别为 `5d3295f61402cc356e9ff994af0d0baa8f3f54885712c525a1f3e34cd6090145`、`07d27fda6499b35a127e2f85715710bc3456687d5e132c15eedfa335aa62f9c9`。generated-guided 包为 `51876feb635126f613a43082c45751246efc64592ac4748e29eb27c22485ee92`，行分组与宽行摘要分别为 `ec28fc0da20a31f26af7d6290bc45160989d13178dc778d910da52585e863400`、`295e0c838a9cf149f1ae80d152053a3e8fe5024d5441e2a25ba0d54d70305123`。包省略输入数据集和隐藏检查目录。 |
| Softmax G0 公开反例反馈后的自动验收，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/softmax_v2/g0-feedback/`，服务器 `/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/softmax-v2/g0-feedback/` | 三请求、六目标形状，编辑、数值及编译错误均拦截，最终G0三进程和170项通过。整体优化验收未通过。包 `softmax-g0-feedback-evidence.tar.gz` SHA-256 为 `18ccf41e68e457edad14f5b3de36523e9c4052be13b53e2ab248d1255afcf595`，摘要为 `f537cd56c75cdec14fb3cf0672a64c7a8d7aa20a355d1946f7dac7981619219b`。最后的软件修复与68项回归单列于包内 `post-run-fixes`，未追改现场结果 |
| Softmax 真实生成 G0 的 v2 交接及失败回退，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/softmax_v2/g0-handoff/`，服务器 `/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/softmax-v2/g0-handoff/` | G0 新26项、三进程及170项通过，两个错误候选自动拒绝。包 `softmax-g0-handoff-evidence.tar.gz` SHA-256 为 `2823a51a9771bd992a1c9d1d3f022034797ff135597d3509cdd97f83e1833543`，摘要 `softmax-closed-loop-summary.json` 为 `b7332e99c1bb0629b353e0165e72f12913dfedadd551ab43aad5c2777c2cd674` |
| Softmax v2 登记父版自动闭环验收，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/softmax_v2/closed-loop/`，服务器 `/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/softmax-v2/closed-loop/` | 五请求、两份有效候选、全十形状独立确认及 510 项附加检查。[方案和边界](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md)。包 `softmax-closed-loop-evidence.tar.gz` SHA-256 为 `65b2249243dbe213b19544733ceb3493a811cad04534e54b5e7df272a8fdb4cd`，摘要为 `27ffda1fbef3ed98f09460783bf09ae4369a56d4b43fa0068ca8a01b183d8dfc` |
| Softmax FP16 v2 开发实测，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/softmax_v2/`，服务器 `/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/softmax-v2/` | [逐形状结果与边界](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md)入库。原始包 `softmax-v2-evidence.tar.gz` SHA-256 为 `561c40ae142e32e845041ba8c76af357c1093d25a5c110dcdaf210cc89b87ac5`，摘要 `softmax-v2-summary.json` 为 `b1d4c3608f888216fd40b607432728cb7accf3a076c01d22e3167fe5dbb4b65d` |
| ReduceSum FP16 v2 开发实测，2026-12-14 | 本地 `多算子优化平台/engineering_workflow/operator_skills/reduce_sum_v2/`，服务器 `/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/reduce-sum-v2/` | [结论和计时边界](../../docs/BW1000硬件感知多轮Agent优化v2实施方案.md)入库。原始包 `reduce-sum-v2-evidence.tar.gz` SHA-256 为 `976ecf2f54c67b641d451cddeeb24bae84011a7d3983c93661f59252f8ba0da3`，摘要 `reduce-sum-v2-summary.json` 为 `fa0d326c12b3a4453500ee66f994991fa65f1fcf52dd98d03c2009c8d8ada703` |
| BW1000 核心源码 | `/srv/shaowenjie-storage/hlk/{agent,optimization,runner,kernels,tasks,...}` | 当前源码及历史已导入仓库根目录；身份见 `docs/repository-source-manifest.json` |
| 工程实验、候选及设备包 | 服务器 `results/engineering/`、`reports/` | 原始材料留在服务器；已部署配置可能依赖这些材料，克隆后须按具体任务恢复 |
| 本地工程历史归档 | `流程/实施证据/多算子优化平台/`、`OP02-v2-DCU/` | 大量冻结快照与压缩包留在本地，选定 v6 评价摘要入库 |
| v6 项目盲评摘要 | [报告](多算子优化平台/engineering_workflow/operator_skills/v6_evaluation01/report.md)、[交付说明](多算子优化平台/engineering_workflow/operator_skills/v6_evaluation01/delivery.md) | 报告和选定小型回执入库，隐藏评价输入、种子和真值留在评价侧 |
| BW1000 早期开发观测 | [设备上限](bw1000-01/device/limits.json)、[基线](bw1000-01/baseline/roofline-six-shapes.csv)、[R04 回放配置](bw1000-01/reduce/R04/experiment.json)、[八算子同卡观测](bw1000-01/operators/shapes.csv) | 供报告复算与历史回放，保留原 PCI、数值版本及采样边界。 |
| 环境重建与 editable 依赖 | 服务器 `env/`、`third_party/`、`runtime/`、`packages/`、`.venv/` | `env/` 的依赖说明、版本与补丁入库；已安装环境、源码依赖及二进制包保留原位置 |

仓库中的旧报告可能指向未上传的原始文件或服务器绝对路径。这些链接是原始材料定位信息，不代表网页上都可直接打开。正式复现必须取得对应归档并核验其既有 manifest/哈希，不能用摘要替代原始证据。

归档传输或未来新增证据时，继续记录任务/源码版本、协议、设备 PCI 身份、运行编号、采样边界和 SHA-256。独立观测分别保留，不能把旧材料改标成新设备实测。

### 早期 BW1000 报告证据归属

`bw1000-01/` 仅收录图表、Profile 工具和研究资料仍引用的 25 项。来源为本仓库 `15eb441` 的第三周记录，按原文件逐一核验 SHA-256，未重做测量。设备上限、算子基线和算子优化目录下原有的 `bw1000-01` 分别对应 `device/`、`baseline/`、`reduce/`。八算子同卡研究对应 `operators/`，引用的三张汇报图对应 `figures/`。其他历史材料保留在清理前提交或本地独立归档。

[ReduceSum 第一轮](bw1000-01/reduce/paired-summary.csv) 与 [第二轮](bw1000-01/reduce/round2/paired-summary.csv) 的三个窗口均按各自的同卡父版复算。R05、R06、R07 共 18 个速度比与原始 JSON 一致。图表只读取这两张表，历史 RTX 5090 图保留原有设备标注和成图，不参与 BW1000 结论。
