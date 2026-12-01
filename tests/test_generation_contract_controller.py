import json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from optimization import generation_contract_study as study

class ExportReached(Exception):pass
class ControllerBindingTests(unittest.TestCase):
 def test_root_export_uses_selected_pci_and_discards_conflicting_masks(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'protocol.json').write_text(json.dumps({'pilot_jobs':[]}));(p/'device-selection.json').write_text(json.dumps({'selected':{'runtime_index':7,'pci_bus_id':'0000:9e:00.0'}}))
   def export(root):
    self.assertEqual(os.environ.get('HLK_DEVICE_PCI'),'0000:9e:00.0')
    self.assertEqual(os.environ.get('HIP_VISIBLE_DEVICES'),'7')
    self.assertNotIn('ROCR_VISIBLE_DEVICES',os.environ)
    self.assertNotIn('CUDA_VISIBLE_DEVICES',os.environ)
    raise ExportReached()
   with patch.dict(os.environ,{'ROCR_VISIBLE_DEVICES':'0','CUDA_VISIBLE_DEVICES':'0'},clear=True),patch.object(study,'check_freeze'),patch.object(study,'decision',return_value='rewrite'),patch.object(study,'export_sources',side_effect=export):
    with self.assertRaises(ExportReached):study.run(p)

if __name__=='__main__':unittest.main()
