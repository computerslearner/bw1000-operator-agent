# Profiler capability verified on 2026-11-12
The existing /opt/dtk/bin/hipprof was tested with a small PyTorch tensor-add program on the assigned card (HIP_VISIBLE_DEVICES=1, PCI 0000:2b:00.0).
Command: hipprof --hip-trace -d /home/ubuntu/hlk/temp/install/profiler -o /home/ubuntu/hlk/reports/env/profiler/torch_add python scripts/smoke_torch.py
Generated files: profiler/torch_add.json, profiler/torch_add.hiptrace.csv, profiler/torch_add.kernel.csv, profiler/torch_add.db.
The CSV and console statistics label duration columns as nanoseconds (TotalDurationNs / AverageNs). The trace is diagnostic data obtained under profiler instrumentation. It is not the project's normal-call benchmark.
Hardware performance counters, actual memory traffic, achieved bandwidth, VGPR/occupancy analyses and a resource-guided optimization experiment have not been validated in this run. Missing measurements must not be represented as zero.
Evidence: /home/ubuntu/hlk/logs/env/profiler_smoke.log.
