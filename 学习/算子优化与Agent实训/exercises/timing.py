"""第 3 课：测量当前 CUDA 流中一组调用的平均毫秒数。"""

import torch


def measure(fn, warmup=10, repeats=50, *, synchronize=True):
    if warmup < 0:
        raise ValueError('warmup 不能小于 0')
    if repeats <= 0:
        raise ValueError('repeats 必须大于 0')

    # 预热不计入正式耗时；同步确保预热已经完成。
    for _ in range(warmup):
        fn()
    if synchronize:
        torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    # Event 与 fn 的 GPU 工作应位于同一设备、同一当前流。
    start.record()
    for _ in range(repeats):
        fn()
    end.record()

    # 等结束标记完成后，读取整组时间并换算为平均单次时间。
    if synchronize:
        end.synchronize()
    milliseconds_per_call = start.elapsed_time(end) / repeats
    return milliseconds_per_call
