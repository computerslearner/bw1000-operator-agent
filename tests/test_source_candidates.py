import difflib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from optimization.candidates import CandidateStore
from runner.compiler import load_candidate, evaluation_source


def change(path, before, after):
    return ''.join(difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True),
        fromfile=f'a/{path}' if before else '/dev/null',
        tofile=f'b/{path}' if after else '/dev/null',
    )).encode()


class CandidateStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.store = CandidateStore(self.folder / 'candidates')
        self.sources = self.folder / 'input'
        self.sources.mkdir()
        self.task = 'op01_f32_weekly_v2'
        self.entry = 'implementation.py'
        self.base_code = 'def build(n, **kwargs):\n    return lambda: n\n'
        (self.sources / self.entry).write_text(self.base_code)
        self.parent = self.store.register(self.task, self.sources, self.entry)

    def test_multi_file_patch_and_registration_are_reproducible(self):
        entry = 'from .helper import add\ndef build(n, **kwargs):\n    return lambda: add(n)\n'
        helper = 'def add(n):\n    return n + 1\n'
        diff = change(self.entry, self.base_code, entry) + change('helper.py', '', helper)
        child = self.store.apply(self.task, self.parent.id, diff)
        self.assertEqual(child.id, self.store.apply(self.task, self.parent.id, diff).id)
        self.assertEqual(child.manifest['parent_id'], self.parent.id)
        self.assertEqual(set(child.manifest['files']), {self.entry, 'helper.py'})
        self.assertEqual(self.store.load(self.parent.id).files[self.entry], self.base_code.encode())
        source = child.materialize(self.folder / 'run')
        self.assertEqual(load_candidate(source, source_root=source.parent).build(3)(), 4)
        self.assertEqual((child.directory / 'change.diff').read_bytes(), diff)

    def test_failed_second_hunk_leaves_no_partial_candidate(self):
        diff = change('helper.py', '', 'value = 1\n') + change(self.entry, 'missing\n', 'changed\n')
        with self.assertRaisesRegex(ValueError, 'patch'):
            self.store.apply(self.task, self.parent.id, diff)
        self.assertEqual({p.name for p in self.store.directory.iterdir()}, {self.parent.id})
        self.assertEqual(self.store.load(self.parent.id).files[self.entry], self.base_code.encode())

    def test_interrupted_publish_cleans_staging_and_retry_can_succeed(self):
        diff = change(self.entry, self.base_code, self.base_code.replace(': n', ': n + 1'))
        with patch('pathlib.Path.rename', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.store.apply(self.task, self.parent.id, diff)
        self.assertEqual({p.name for p in self.store.directory.iterdir()}, {self.parent.id})
        self.assertEqual(self.store.apply(self.task, self.parent.id, diff).manifest['parent_id'], self.parent.id)

    def test_patch_rejects_wrong_task_and_paths_outside_bundle(self):
        diff = change(self.entry, self.base_code, self.base_code.replace(': n', ': n + 1'))
        with self.assertRaisesRegex(ValueError, 'task'):
            self.store.apply('op02_f32_weekly_v2', self.parent.id, diff)
        with self.assertRaises(ValueError):
            self.store.apply(self.task, self.parent.id, change('../external.py', '', 'value = 1\n'))
        self.assertFalse((self.store.directory / 'external.py').exists())

    def test_load_rejects_modified_files_and_manifest(self):
        (self.parent.directory / 'source' / self.entry).write_text('modified\n')
        with self.assertRaisesRegex(ValueError, 'hash'):
            self.store.load(self.parent.id)
        (self.parent.directory / 'source' / self.entry).write_text(self.base_code)
        path = self.parent.directory / 'manifest.json'
        path.write_text(path.read_text().replace(self.task, 'op02_f32_weekly_v2'))
        with self.assertRaisesRegex(ValueError, 'identity'):
            self.store.load(self.parent.id)

    def test_worker_reconstructs_bundle_and_checks_auxiliary_source(self):
        diff = change('helper.py', '', 'value = 1\n')
        child = self.store.apply(self.task, self.parent.id, diff)
        report = self.folder / 'run'
        report.mkdir()
        source = child.materialize(report / "source_bundle")
        request = {'source': str(source), 'source_hash': child.manifest['files'][self.entry],
                   'source_candidate_id': child.id, 'task_key': self.task,
                   'source_manifest_sha256': child.manifest_sha256,
                   'task_hash': child.manifest['task_hash']}
        entry, root = evaluation_source(request, report)
        self.assertEqual((entry, root), (source, report / 'source_bundle' / 'source'))
        for invalid in (None, "invalid", "0" * 64):
            modified = dict(request, source_manifest_sha256=invalid)
            with self.subTest(digest=invalid), self.assertRaisesRegex(ValueError, 'manifest hash'):
                evaluation_source(modified, report)
        (root / 'helper.py').write_text('value = 2\n')
        with self.assertRaisesRegex(ValueError, 'hash'):
            evaluation_source(request, report)
