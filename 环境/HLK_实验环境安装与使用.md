# HLK BW1000 实验环境安装与使用

> **阅读范围说明（2026年11月12日补充）：**本文保留G1安装验收时点的环境与操作记录。后续首题四件套、尾块反例和独立开发计时已经完成；当前总体进度以[实施记录与现状说明](../流程/md/韩灵康_BW1000毕业设计_实施记录.md)为准。

> 2026年11月12日完成远程安装和运行验证。**G1“环境可运行”通过。**当前环境已能执行适配PyTorch计算，并将TileLang-Hygon自定义内核编译、运行在指定BW1000上。尚未开展正式性能验收。

## 1. 当前使用入口

在服务器新终端执行：

```bash
cd /srv/shaowenjie-storage/hlk
source env/activate.sh
```

本次项目仅使用物理卡01：HIP运行时原始编号1，屏蔽后程序中的逻辑设备为cuda:0。每次检查脚本都会核对PCI地址，再进行计算。请勿把激活后的逻辑0理解为物理0。

```bash
python scripts/smoke_torch.py
python scripts/smoke_tilelang.py
python -m pip check
```

注意：smoke_torch.py会刷新reports/env/smoke.json中的基础检查状态。按上述顺序执行，由smoke_tilelang.py补齐内核结果。保留本轮原始冷编译证据的smoke_cold.json，不覆盖它。

环境脚本只影响当前shell及子进程，没有写入公共Shell配置。每个新终端重新source一次。

## 2. 实际安装版本

| 组件 | 实测版本／位置 |
|---|---|
| Python | 3.10.12；/srv/shaowenjie-storage/hlk/.venv/bin/python |
| 共享DTK | /opt/dtk → /opt/dtk-25.04.2；复用原安装 |
| 编译器 | DCC 25.08.0-0、Clang 17.0.0 |
| PyTorch发行包元数据 | 2.5.1+das.opt1.dtk25042 |
| torch.__version__ | 2.5.1；与发行包元数据分别记录 |
| torch.version.hip | 6.3.25405 |
| TileLang-Hygon | 0.1.12+cuda.git28bb2c7e |
| 固定源码提交 | 28bb2c7e214323efdebefea7d4772970db48c6c0 |
| TVM-FFI | apache-tvm-ffi==0.1.11 |
| DLPack扩展 | torch-c-dlpack-ext==0.1.5+hlk.hip1；本地HIP构建及加载补丁 |
| NumPy | 1.26.4 |

TileLang的“+cuda”是该源码生成的打包标签。实际CMake启用了HCU/ROCm、关闭CUDA；实测目标为hcu、mcpu=gfx936，生成并执行HCU内核。完整依赖以env/packages.txt为准。

## 3. 指定设备与已验证范围

- 物理条目：card1，用户记号01。
- 设备名称：BW1000_H。
- PCI地址：0000:2b:00.0。
- 设备唯一标识：TEH96408080601。
- HIP原始编号：1；设置HIP_VISIBLE_DEVICES=1后逻辑编号0。
- 架构：gfx936:sramecc+:xnack-。
- 总显存：65520MiB。
- 安装前采样已有33355MiB显存占用，计算利用率0%。这不构成整卡独占证明。

若机器重启或设备枚举发生变化，先在未加载设备屏蔽变量的新shell中执行scripts/probe_device_mapping.py，并核对PCI对应关系。该脚本拒绝在已屏蔽设备的环境中重写映射。未核实映射时不运行计算。

## 4. 本次实际通过的检查

| 检查 | 结果与证据 |
|---|---|
| 真实PyTorch计算 | 指定卡上16元素FP32加法、同步和答案比较通过 |
| 自定义HCU内核 | FP32 y=relu(a+b)，N=1024和1003，各使用种子0、1、2，六例全部通过 |
| 数值与接口 | 六例最大绝对误差0；输出形状、dtype、设备正确；输入未修改 |
| 冷编译 | 禁用TileLang缓存后运行通过，记录于reports/env/smoke_cold.json |
| 新进程重入 | 从新的无profile shell激活环境后重新运行六例通过 |
| 依赖一致性 | pip check返回No broken requirements found |
| Profiler | hipprof对短PyTorch任务采集成功，生成HIP API与Kernel轨迹、CSV和数据库 |

这六例属于环境冒烟验证。在本文所记录的G1时点，尾块反例、任务四件套及独立计时工具尚未完成，单凭这六例不能宣布G2通过。上述首题开发工作已在后续完成，当前G2范围与证据见实施记录；仍未取得正式加速验收结果。

## 5. 版本选择与兼容处理

最初尝试的提交53f57d21868a209fcbb1b9c31b2bada4a2f886cf能够构建、导入，但其HCU模板使用当前DCC无法识别的异步LDS和asyncmark内建函数，实际内核编译失败。因此本次最终固定到引入该变化之前的官方提交28bb2c7e。未修改公共DTK、驱动或它们的软链接。

在本次最终版本，检查脚本显式使用设备实测架构：

```python
arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
target = {"kind": "hcu", "mcpu": arch}
kernel = tilelang.compile(main, target=target)
```

DLPack预编译扩展依赖NVIDIA库，改用源码按当前HIP PyTorch构建。该扩展0.1.5的加载器仍按“cuda可用”选择cuda后缀，但源码HIP构建产物名为rocm后缀，因此修正加载器的HIP分支，并使用本地版本号0.1.5+hlk.hip1记录区别。补丁见env/patches/torch-c-dlpack-ext-hip.patch，源码保存在third_party/torch-c-dlpack-ext，生成wheel保存在packages/。

构建所需gflags、glog和unwind开发文件从Ubuntu软件包下载并解压到runtime/sysroot，未执行sudo apt install。普通Python依赖使用清华PyPI镜像；PyTorch来自光源社区适配wheel。GitHub下载较慢时使用了下载代理传输子模块；最终源码和全部子模块均按Git对象固定提交核对，TileLang源码git status为空。

## 6. 文件位置与复现材料

| 路径（均相对/srv/shaowenjie-storage/hlk） | 用途 |
|---|---|
| env/activate.sh | 每次进入实验环境 |
| env/environment.json | 机器、组件、设备映射与构建信息 |
| env/packages.txt | 实际解释器依赖快照 |
| env/constraints.txt | 锁定海光PyTorch，后续安装依赖时使用 |
| env/device_mapping.json | 未屏蔽设备时的原始HIP编号与PCI映射 |
| env/rejected_versions.json | 较新版本不兼容的原因和证据 |
| reports/env/smoke_cold.json | 本轮冷编译及六例检查原始记录 |
| reports/env/smoke.json | 新进程复现后的检查结果 |
| reports/env/add_relu_1024.hip、add_relu_1003.hip | 实际生成的内核源码 |
| reports/env/pip_check.log | 依赖一致性结果 |
| reports/env/profiler/ | 短任务Profiler原始输出 |
| logs/env/build_tilelang_compatible.log | 最终版本构建日志 |
| logs/env/smoke_tilelang_compatible.log | 最终版本冷编译与执行日志 |
| logs/env/reentry_validation.log | 新进程复现和环境记录 |
| scripts/build_dlpack.sh、build_tilelang.sh | 本项目当前源码的重建入口 |
| temp/2026-11-12-BW1000-env-install/ | 初始安装和排障过程脚本 |

后续安装普通依赖时，先激活环境，并带上约束文件，例如：

```bash
python -m pip install -c /srv/shaowenjie-storage/hlk/env/constraints.txt <需要的包>
```

不要直接升级torch或安装另一个tilelang发行包。当前TileLang为editable安装，依赖third_party/tilelang-hygon源码及build产物；不要删除或移动该目录。packages中的适配包和补丁wheel保留用于重建。

本次结束时，项目约占4.5GB，根分区约余26GB；这是采样值，不是个人配额。后续大规模构建和实验仍需关注根分区空间。

## 7. 下一步

安装验收后提出的首题任务整理、尾块反例和独立开发计时已经完成。2026年11月26日已在原工程补齐HCU后端目录、受限Agent与Qwen真实决策联调；DSH、完整计时/Profile反馈与正式实验继续待办。具体状态和下一步以[实施记录](../流程/md/韩灵康_BW1000毕业设计_实施记录.md)为准，环境固定版本与安装历史仍按本文原时点理解。

本地“HLK_当前实验环境说明_20261112.md”继续保留为安装前快照。环境使用命令和固定版本参照本文，当前总体进度参照实施记录。

## 8. 来源

- [固定的TileLang-Hygon源码](https://github.com/tile-ai/tilelang-hygon/tree/28bb2c7e214323efdebefea7d4772970db48c6c0)
- [固定版本运行依赖](https://github.com/tile-ai/tilelang-hygon/blob/28bb2c7e214323efdebefea7d4772970db48c6c0/requirements.txt)
- [PyTorch适配组合的官方实践](https://www.scnet.cn/help/docs/mainsite/ai/practice/application/reservoir/index.html)
- 本次服务器原始日志、环境JSON、检查报告与生成源码。首次检查和安装日志均保留，不将失败记录改写为成功。

