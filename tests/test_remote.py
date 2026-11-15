import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from scripts.remote import restore_results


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
