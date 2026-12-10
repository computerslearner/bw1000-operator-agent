set -eo pipefail
cd /home/ubuntu/hlk
source env/activate.sh
export A04_DIR=$PWD/results/engineering/week3_operator_baselines/bw1000-01/A04 PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 HIP_VISIBLE_DEVICES=7 HLK_DEVICE_INDEX=7 HLK_DEVICE_PCI=0000:9e:00.0
d="$A04_DIR/measurement"
exec 9>>results/source_optimization/.card-0000_9e_00.0.lock
flock -w 60 9
for arm in normal candidate reference; do
    python "$d/measure.py" "window-before-$arm"
    if [ "$arm" = normal ]; then
        python "$d/measure.py" normal > "$d/normal.log" 2>&1
    else
        mkdir -p "$d/$arm/temp"
        /opt/dtk/bin/hipprof --hip-trace --hiptx-trace --trace-args --trace-off -d "$d/$arm/temp" -o "$d/$arm/trace" "$VIRTUAL_ENV/bin/python" "$d/measure.py" "$arm" > "$d/$arm/capture.log" 2>&1
    fi
    python "$d/measure.py" "window-after-$arm"
done
