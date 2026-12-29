# Qwen3.8 分族复用与归约精度验证

**结论**　对已测的 6 个形状保留分族替换建议。三组新组合都通过独立确认。以 PyTorch 为参照，主集达到 1.5 倍的形状仍是 27/30，未见形状仍是 5/6。暂不升级冻结版本。所有结果均为开发验证，formal_performance_eligible=false。

[预登记方案](../../../docs/superpowers/plans/2026-12-29-hip-forge-qwen-stability.md) · [机器摘要](summary.json) · [原冻结报告](../hip_v9_final_freeze_20261229/REPORT.md)

## 版本差异和选择依据

Qwen v9 预实验完成 10/10，几何平均 4.1209×。终版 9/10 的 4.4497× 只覆盖成功项，85/90 达标。缺少 ReduceSum 的终版均值无法与全十题直接比较。候选生成与晋升路径发生变化，即使同码也可能丢失局部强实现。这里固定终版父候选，用同卡复测的历史实现验证可恢复的损失，不把差值全部归因于模型。

历史消融按组别、计划与实际种子复核。SiLU 关闭与开启分别为 3.6197× 和 3.8512×，各 3/3。Softmax 缺少关闭组。连续两次未晋升再触发的离线回放将 95 次机会中的 77 次注入缩到 6 次符合条件，无法由回放推断性能增幅。

## 变更形状相对冻结父版

BW1000 Card 5，PCI 0000:b8:00.0，CPU 112，禁用 ctypes 回退。三题各十形状，先验证父版和历史候选，再用两轮 A/A、三轮 A/B 筛选。按父版分族，要求全族通过冻结 gain 判据和额外 4% 漂移及相对 IQR 门槛。MatMul 的 wide_long_k 对应多个历史实现，保留父版。重建后另测新组合，验证 150 份筛选和 30 份独立原始计时报告，两个阶段不共用报告。下表耗时是三个独立 A/B 窗口中位数的中位数，加速比按各自成对窗口计算。

|算子|形状|父版 μs|组合 μs|三次加速比|
|---|---|---:|---:|---|
|[rmsnorm_v1](confirmation/rmsnorm_v1/result.json)|M04|9.957|4.393|2.2598× / 2.2701× / 2.2666×|
|[residual_rmsnorm_v1](confirmation/residual_rmsnorm_v1/result.json)|M01|9.097|4.158|2.1358× / 2.1880× / 2.1888×|
|[residual_rmsnorm_v1](confirmation/residual_rmsnorm_v1/result.json)|M04|10.073|6.655|1.5125× / 1.5141× / 1.5103×|
|[matmul_v1](confirmation/matmul_v1/result.json)|M04|45.312|33.625|1.3477× / 1.3459× / 1.3472×|
|[matmul_v1](confirmation/matmul_v1/result.json)|M02|20.222|15.941|1.2676× / 1.2693× / 1.2686×|
|[matmul_v1](confirmation/matmul_v1/result.json)|L04|313.546|261.811|1.1975× / 1.1975× / 1.1978×|

## 整题观察与未见形状

相对 PyTorch 的单轮结果，箭头从父版指向组合版。每题主集十形状，未变形状的时间波动不归功于替换。H01、H02 曾被观察过，全部六处路由的源码哈希均未改变，不能将差异视为泛化增益。

|算子|主集几何平均|≥1.5×|未变形状耗时比范围（父/组合）|H01|H02|
|---|---:|---:|---:|---:|---:|
|[rmsnorm_v1](confirmation/rmsnorm_v1/main.json)|7.6341× → 8.2943×|10/10 → 10/10|0.984–1.056|11.9497× → 12.3782×|11.2751× → 11.4238×|
|[residual_rmsnorm_v1](confirmation/residual_rmsnorm_v1/main.json)|8.8364× → 9.8770×|10/10 → 10/10|0.977–1.011|13.2866× → 13.7510×|14.5538× → 13.6755×|
|[matmul_v1](confirmation/matmul_v1/main.json)|1.8772× → 1.9977×|7/10 → 7/10|0.973–1.015|0.8626× → 0.8671×|2.6750× → 2.6820×|

MatMul 组合版 L01、M03、M04 分别约 1.391×、1.376×、1.365×。M04 虽然比父版快约 35%，仍低于目标。下一步应对这类形状单独拓展候选，并用新留出集核验。H01 只作回归信号，不纳入搜索。

## ReduceSum 误差与修复

[复现记录](repair/reduce_sum_v1/baseline.json)保留原 gd1 内核，仅把未使用的 grid.y 从列数改为 1，避免多个块写同一行。L04 仍有一行超差，最大绝对误差 1.52588e-5。[诊断](attribution/reduce_sum_v1/result.json)的 CPU 模拟与实卡 2048 行完全一致。问题行相对高精度诊断和的误差在线程内为零，Wave64 后为 8.94e-6，块内汇总后保持该量级，参考误差 2.50e-6 且方向相反。正式参考和容差未变。

[模型修复](repair/interruption.json)仅向 Qwen3.8-Flash-Next 发起首个标准臂请求，900 秒超时，计划六项中有效结果为零。按停止规则未重试，无成功率或两臂比较。未调用 GPT。

[独立工程对照](control/reduce_sum_v1/result.json)在上述源码上保留 256 线程和线程内 Kahan，改为 FP32 TwoSum 树并传递残差，共享内存从 1024 增至 2048 字节。原生成验证通过，未测吞吐，也未验证 Holdout。不能记为 Qwen 自主修复或补入原冻结统计。

## 复核与归档

在本分支根目录运行 `python -m scripts.summarize_qwen_stability` 重算并比对摘要。在本目录运行 `sha256sum -c manifest.sha256`。原始计时、模型请求、编译物仅留在 BW1000 的 /home/ubuntu/tmp/hip-forge-qwen-stability-20261229。原始 runs、reports 和候选清单共 5824 项，哈希见中断记录。另存 control.sha256，其 SHA-256 为 d616c37126b59b20ba9133a2b4b2c59a58baf86f3d33df702d897409eb1fccef。远端及本地证据扫描未发现凭据。收尾时 Cards 4–7 各为 0% 和 10 MiB。
