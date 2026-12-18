# MMAC 固定配置主线重建

本目录保存第五周接手后重建的 MMAC 主线候选。候选固定使用 TileLang/HCU `128×128×32`、256 threads、swizzled LDS 和两级 K 流水；`build(m,k,n)` 不按形状选择 tile、线程或后端。

覆盖范围：1024³、2048³、K=270/530/1040 尾块和生命周期。候选在 HCU4（PCI `0000:86:00.0`）通过 8/8 正确性检查，最大绝对误差 `9.77e-4`。三窗口完整调用结果为：1024³ 父版/候选 `0.59–0.60×`，2048³ `0.57×`，因此按零退化门槛保留父版。

编译时保留了 TileLang 向量化降级和数据竞争告警；没有关闭告警或把它们改判为性能证据。候选未使用 HIP-Direct、Hybrid 或形状分派。

证据：[固定候选](fixed_pipeline_128x128.py) · [运行清单](evidence_fixed_v1/run_manifest.json) · [正确性](evidence_fixed_v1/correctness.json) · [速度汇总](evidence_fixed_v1/window_speedups.json)
