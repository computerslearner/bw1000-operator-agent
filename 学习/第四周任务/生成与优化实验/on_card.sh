#!/bin/bash
set -eo pipefail
cd /srv/shaowenjie-storage/hlk-learning/week4-generation-harness-20261212
source env/activate.sh >/dev/null
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HLK_LEARNING_BATCH="${HLK_LEARNING_BATCH:-three-scales}"
case "$HLK_LEARNING_BATCH" in three-scales|harness-improvement) ;; *) exit 2 ;; esac
export HLK_DEVICE_INDEX=$(python -c 'import json,os; print(json.load(open("learning/"+os.environ["HLK_LEARNING_BATCH"]+"/device-selection.json"))["selected"]["runtime_index"])')
export HLK_DEVICE_PCI=$(python -c 'import json,os; print(json.load(open("learning/"+os.environ["HLK_LEARNING_BATCH"]+"/device-selection.json"))["selected"]["pci_bus_id"])')
export HIP_VISIBLE_DEVICES="$HLK_DEVICE_INDEX"
export HLK_STAGE_CARD_LOCK=1
exec taskset -c 100-103 "$@"
