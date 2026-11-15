from pathlib import Path
import tempfile
import unittest
from scripts.deploy_wsl import deploy


class DeployTests(unittest.TestCase):
    def test_refresh_preserves_student_work_and_environment(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp) / 'source', Path(temp) / 'target'
            (source / 'exercises').mkdir(parents=True)
            (target / 'exercises').mkdir(parents=True)
            (target / '.venv').mkdir()
            (target / '.venv/keep').write_text('environment')
            (source / 'exercises/a.py').write_text('starter')
            (target / 'exercises/a.py').write_text('my answer')
            (source / 'README.md').write_text('new lesson')
            changed = deploy(source, target)
            self.assertEqual(changed, ['exercises/a.py'])
            self.assertEqual((target / 'exercises/a.py').read_text(), 'my answer')
            self.assertEqual((target / '.venv/keep').read_text(), 'environment')
            self.assertEqual((target / 'README.md').read_text(), 'new lesson')

    def test_refresh_updates_untouched_files_but_keeps_notes(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp) / 'source', Path(temp) / 'target'
            source.mkdir()
            (source / 'README.md').write_text('lesson one')
            (source / 'notes.md').write_text('initial notes')
            deploy(source, target)
            (target / 'notes.md').write_text('my handwritten notes')
            (source / 'README.md').write_text('lesson two')
            (source / 'notes.md').write_text('new notes')
            self.assertEqual(deploy(source, target), ['notes.md'])
            self.assertEqual((target / 'README.md').read_text(), 'lesson two')
            self.assertEqual((target / 'notes.md').read_text(), 'my handwritten notes')
            self.assertEqual(deploy(source, target), ['notes.md'])


if __name__ == '__main__':
    unittest.main()
