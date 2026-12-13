"""Restore physical-card locking per GPU stage in the isolated learning runtime."""
from pathlib import Path
from runner.contract import ROOT

assert ROOT.name=='week4-generation-harness-20261212'
path=ROOT/'optimization/jobs.py'
source=path.read_text()
if 'HLK_STAGE_CARD_LOCK' not in source:
    old='def device_slot(path=LOCK, *, wait_seconds=0):'
    assert source.count(old)==1
    source=source.replace(old,'def _file_slot(path=LOCK, *, wait_seconds=0):')
    marker='def receipt_result(receipt):'
    wrapper='''@contextmanager
def device_slot(path=LOCK, *, wait_seconds=0):
    from contextlib import ExitStack
    import os
    import re
    with ExitStack() as stack:
        # Model, run-state and candidate-store mutexes never acquire a GPU card.
        if Path(path) == LOCK and os.environ.get("HLK_STAGE_CARD_LOCK") == "1":
            pci = os.environ["HLK_DEVICE_PCI"]
            if not re.fullmatch(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\\.[0-7]", pci):
                raise ValueError("Invalid physical PCI for the stage lock")
            card = LOCK.parent / (".card-" + pci.replace(":", "_") + ".lock")
            stack.enter_context(_file_slot(card, wait_seconds=max(wait_seconds,1800)))
        slot = stack.enter_context(_file_slot(path, wait_seconds=wait_seconds))
        yield slot


'''
    assert source.count(marker)==1
    source=source.replace(marker,wrapper+marker)
    compile(source,str(path),'exec')
    path.write_text(source)
admission=ROOT/'agent/generation_verified.py'
text=admission.read_text()
old='with device_slot(lock):'
if old in text:
    assert text.count(old)==1
    admission.write_text(text.replace(old,'with device_slot(lock, wait_seconds=120):'))
print('Per-stage card locks and local model-admission wait installed in learning runtime only')
