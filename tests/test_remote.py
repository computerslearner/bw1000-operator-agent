import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from scripts.remote import pack, remote, restore_results


def archive(entries):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode='w:gz') as tf:
        for name, data in entries:
            member = tarfile.TarInfo(name)
            if data is None:
                member.type = tarfile.DIRTYPE
                tf.addfile(member)
            else:
                member.size = len(data)
                tf.addfile(member, io.BytesIO(data))
    return output.getvalue()


class ResultTransferTests(unittest.TestCase):
    def test_push_excludes_destination_machine_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'configs').mkdir()
            (root / 'configs/gpu.env').write_text('export CUDA_VISIBLE_DEVICES=GPU-source-machine')
            (root / 'configs/remote.example.json').write_text('{}')
            with patch('scripts.remote.ROOT', root):
                data = pack()
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                self.assertNotIn('configs/gpu.env', archive.getnames())
                self.assertIn('configs/remote.example.json', archive.getnames())

    def test_password_jump_host_can_use_configured_timeout(self):
        config = {'host': 'company-server', 'batch_mode': False, 'connect_timeout': 120}
        with patch('scripts.remote.subprocess.run') as run:
            remote(config, 'hostname')
        command = run.call_args.args[0]
        self.assertIn('BatchMode=no', command)
        self.assertIn('ConnectTimeout=120', command)
        self.assertEqual(command[-2:], ['company-server', 'hostname'])

    def test_pulling_reports_keeps_the_local_course_index(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'results').mkdir()
            (root / 'results/README.md').write_text('local notes and index')
            restore_results(archive([('results/README.md', b'old server index'), ('results/run.json', b'{}')]), root)
            self.assertEqual((root / 'results/README.md').read_text(), 'local notes and index')
            self.assertEqual((root / 'results/run.json').read_bytes(), b'{}')

    def test_root_directory_and_nested_report_are_accepted(self):
        with tempfile.TemporaryDirectory() as temp:
            restore_results(archive([('results', None), ('results/trial/run.json', b'{}')]), Path(temp))
            self.assertEqual((Path(temp) / 'results/trial/run.json').read_bytes(), b'{}')

    def test_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            for name in ['results/../escape', '/results/report', 'other/report']:
                with self.assertRaises(ValueError):
                    restore_results(archive([(name, b'bad')]), Path(temp))

    def test_existing_symlink_cannot_redirect_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'course'
            outside = Path(temp) / 'outside'
            (root / 'results').mkdir(parents=True)
            outside.mkdir()
            (root / 'results/link').symlink_to(outside, target_is_directory=True)
            with self.assertRaises(ValueError):
                restore_results(archive([('results/link/report', b'bad')]), root)
            self.assertFalse((outside / 'report').exists())
