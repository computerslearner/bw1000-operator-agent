# HIP-Forge v9 Qwen 预实验归档审计

- 模型：Qwen3.8-Flash-Next（仅本地 http://127.0.0.1:8003/v1）
- formal_performance_eligible：false
- 口径 A：同 v7 骨架，10 算子独立审计，Track B 不混入
- 统计：失败样本不填 0，completion_rate 与 observed_pass_mean/std/95% CI 分列

## Table 1 · 口径 A 10 算子
| 算子 | verdict | vs PyTorch | vs G0 | >=1.5x | core @SLOT | unstable rounds | Holdout |
|---|---|---:|---:|---:|---:|---:|---:|
| add_relu_fp16_v1 | PASS | 5.0454 | 1.6384 | 10 | 1/2 | 0 | 2 |
| silu_fp16_dev_v1 | PASS | 3.8086 | 1.475 | 10 | 0/1 | 0 | 2 |
| swiglu_fp16_v1 | PASS | 4.9221 | 1.6313 | 10 | 1/3 | 0 | 2 |
| reduce_sum_v1 | PASS | 2.1397 | 1.9332 | 9 | 2/2 | 0 | 2 |
| softmax_v1 | PASS | 3.386 | 2.3494 | 10 | 0/2 | 1 | 2 |
| rmsnorm_v1 | PASS | 9.1307 | 1.6587 | 10 | 0/0 | 3 | 2 |
| layernorm_compat_v1 | PASS | 4.9695 | 1.9165 | 10 | 0/0 | 3 | 2 |
| residual_rmsnorm_v1 | PASS | 11.0015 | 1.6125 | 10 | 1/2 | 3 | 2 |
| matmul_v1 | PASS | 2.1686 | 5.977 | 7 | 0/1 | 0 | 2 |
| matmul_bias_silu_v1 | PASS | 1.9036 | 17.6271 | 3 | 0/3 | 0 | 2 |

几何平均 vs PyTorch：4.120856638936533
完成率：1.0

## Table 2 · 20 个正式 Holdout H01/H02
| 算子 | Holdout | G0(us) | Opt(us) | PyTorch(us) | Opt/G0 | Opt/PyTorch |
|---|---|---:|---:|---:|---:|---:|
| track_a | H01 | 4.413 | None | 27.967 | 1.0 | 6.3373 |
| track_a | H02 | 27.618 | None | 123.709 | 1.0 | 4.4793 |
| l3 | H01 | 5.78 | None | 22.614 | 1.0 | 3.9122 |
| l3 | H02 | 21.197 | None | 107.608 | 1.0 | 5.0765 |
| l3 | H01 | 4.989 | None | 20.724 | 1.0 | 4.1543 |
| l3 | H02 | 55.673 | None | 370.916 | 1.0 | 6.6624 |
| track_a | H01 | 5.3 | None | 14.108 | 1.0 | 2.6617 |
| track_a | H02 | 6.782 | None | 17.022 | 1.0 | 2.5097 |
| l3 | H01 | 30.729 | None | 84.273 | 1.0 | 2.7424 |
| l3 | H02 | 36.978 | None | 132.806 | 1.0 | 3.5915 |
| track_a | H01 | 10.663 | None | 155.03 | 1.0 | 14.5386 |
| track_a | H02 | 17.002 | None | 238.029 | 1.0 | 14.0001 |
| l3 | H01 | 11.881 | None | 81.03 | 1.0 | 6.8203 |
| l3 | H02 | 18.336 | None | 143.265 | 1.0 | 7.8133 |
| track_a | H01 | 13.894 | None | 239.14 | 1.0 | 17.2114 |
| track_a | H02 | 25.765 | None | 381.261 | 1.0 | 14.7974 |
| matmul_v1 | H01 | 25.769 | None | 21.395 | 1.0 | 0.8303 |
| matmul_v1 | H02 | 25.416 | None | 46.485 | 1.0 | 1.829 |
| track_a | H01 | 42.199 | None | 48.618 | 1.0 | 1.1521 |
| track_a | H02 | 36.615 | None | 118.086 | 1.0 | 3.2251 |

## Table 3 · N=3 消融（t=4.303）
| 算子 | 臂 | completion_rate | observed_pass_mean | observed_pass_std | 95% CI half-width |
|---|---|---:|---:|---:|---:|
| silu_fp16_dev_v1 | skill_off | 1.000 | 3.706133 | 0.069056 | 0.171558 |
| silu_fp16_dev_v1 | on_stagnation | 1.000 | 3.8512 | 0.173922 | 0.43208 |
| softmax_v1 | skill_off | 0.000 | None | None | None |
| softmax_v1 | on_stagnation | 1.000 | 3.348667 | 0.162243 | 0.403067 |

## Table 4 · 口径 B Track B vs Oracle-v9-ext
| 算子 | Agent verdict | Oracle vs PyTorch | Oracle Opt/G0 | kmaj tried/kept | split_k tried/kept | Holdout keys |
|---|---|---:|---:|---:|---:|---|
| matmul_v1 | PASS | 2.6573 | 5.1569 | 123/0 | 48/0 | H01,H02 |
| matmul_bias_silu_v1 | PASS | 3.1176 | 4.4101 | 63/0 | 0/0 | H01,H02 |

secret_scan_hits：0
