# Qwen2.5-7B 注意力后的 BF16 RMSNorm

用真实模块的输入形状、stride 和权重核对计算次序。目标宽度 3584，输入与 gamma 为 BF16。平方和、均值及 rsqrt 使用 FP32，epsilon 为 1e-6。先把归一化结果舍入 BF16，再与动态 gamma 相乘并舍入。逐层回放用原模块输出验对，同时保留保护区、输入只读和逐元素误差结果。

从同卡父版 Profile 读取完整调用和两次发射的各自观测。设备事件跨多次发射的均值包含主机提交间隙。行分组减少一行使用的 lane 数，预先计算每个 lane 的列数和 grid。每块 256 线程时，1、2、4、8 行的每 lane 列数分别为 14、28、56、112。受控预填充实测中，65、128、129 行的多行方案均未在三进程中稳定超过单行父版。

若目标是**模块调用时延**，父版分别发射统计与缩放核时，可先比较单块负责一行、一次发射完成两步的实现。核间逆均方根张量及其分配随之消失。保持父版的累加顺序和两次 BF16 舍入，用同一组真实激活验证。上述三个形状的工程候选对两核父版达到 2.01–2.12×。若目标是**整请求时延**，按模型实际前向重新配对，用相同提示、KV cache 和生成步数检查 token、logits 及完整 wall。本轮仅替换预填充阶段 28 个注意力后归一化，三次解码沿用原模块。整请求收益未过 3% 门槛。只向已验证的比较边界和形状引用收益。

在 HCU 工程使用 `python -m agent.qwen_norm_advisor --help` 查看有同卡 Profile 的机制选择入口。`--objective fragment` 或 `--objective request` 明确优化目标。以 `results/engineering/operator_skills/depth08/parent-profile.json` 和 `results/engineering/operator_skills/release01/norm.hip` 可回放父版输入。检查实际请求、模型回执和所选机制，再用独立计时评价。

证据见 `results/engineering/operator_skills/depth08/result.json`。

## 深度09 的原因诊断与修复

深度08 的模型选择“keep”有三项可追溯原因。第一，模型看到的是 128×3584 的模块 Profile 和预填充目标，没有看到解码阶段的 84 次单行调用，因此无法判断单行融合会覆盖足够多的请求工作。第二，原始提示把单独采集的 inverse、apply Event 区间与完整调用 wall 放在一起，Agent 将它们当成可相减的分解，得到过小的可优化空间。Event 区间包含异步提交边界，不能与分配包含的 wall 直接相减。第三，直接把融合核用于预填充时，两个逆平方根路径可能相差一个 FP32 最小步长，并使归一化值跨过 BF16 舍入边界。一个真实 96 行调用在第 13 层出现了该反例。将框架计算的逆平方根交给自定义缩放核可恢复该次输出，因此应保留预填充的原始路径。

解码专用分派满足更窄的契约。batch=1、最后一维 3584、单行 BF16 输入、epsilon=1e-6 时，融合核只用于 input、post-attention 和 final RMSNorm。预填充行数继续使用框架实现。三次独立进程和 65、96、111 行留出请求均逐步检查 token、有限值和原始 logits 字节。全归一化站点的请求加速为 1.057–1.081×，仅 post-attention 站点为 1.026–1.038×。任一站点出现 bitwise logits 差异、非有限值或形状契约变化时回退。

Agent 入口现在要求 request 目标同时登记覆盖调用数和请求 wall，并给出串行覆盖估计。估计只用于决定是否值得探测，不能替代完整请求计时。带 `--probe` 的一次提案会调用 `agent.qwen_norm_probe`，在绑定物理卡上重新编译候选并做三次独立完整模块配对。模块目标与请求目标分别记录。盲测中开放“fuse”后模型仍有 5/6 次选择融合，说明只给 keep/行分组的动作空间会抑制方向发现，实际是否采用仍由解码级精度和收益门禁决定。

证据见 `results/engineering/operator_skills/depth09/result.json`、`strict*.json`、`rounding.json` 和 `blind-scores/fuse/result.json`。


## 长解码的归约和倒数平方根

depth10 在 65-token 提示上发现，depth09 单行核在第 14 次前向开始出现 logits 差异，第 32 次首次改变贪心 token。模型层 12 的 input_layernorm 将同一元素舍入到两个相邻的 BF16 值。验收时保存每一步所有 logits 的原始字节比较、token 及首个差异位置。测量对象为 batch1、宽 3584、同流执行的真实权重推理。短序列通过后，再使用长序列和独立提示检验。

按当前安装的 ATen 连续 FP32 mean 归约顺序累加平方和。均值使用 FP32 倒数乘法。单行单块中由一个线程计算高精度倒数平方根并转回 FP32，再广播给所有线程。对 2,048 个宽度 3584 的输入分别比较均值和倒数平方根。均值全部一致后，近似 rsqrtf 仍有 150 个结果偏离框架值。在本批样本上，FP64 计算后转回 FP32 的结果全部一致。保留乘 gamma 前的 BF16 舍入。

当前长解码入口为 optimization.qwen_norm_dispatch.use_decode_fused_norm(model)，选择带有 qwen_decode_ordered_launch 符号的新设备包。显式传入旧库时退回模型原实现。此入口按张量形状选择单行调用。多行提示保留原模型；单 token 提示也会命中单行条件，其独立请求语义仍需另测。Agent 的单行 fuse 探测复用同一源码，检查真实模块输出的原始字节。depth10 的工程内核和盲测模型成绩分别登记。证据见 results/engineering/operator_skills/depth10/result.json。


单 token 提示 A 现已实测。128 次前向包含首次预填充，57 个站点共进入单行融合 7296 次。中文、代码和英文多 token 提示各进入 7239 次。三次独立进程逐步检查完整 logits 原始字节和贪心 token，记录见 depth11 的 request0.json 至 request2.json。实际部署频率仍待采集。
