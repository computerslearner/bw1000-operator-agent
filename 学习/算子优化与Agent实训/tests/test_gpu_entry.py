from pathlib import Path
import os
import subprocess
import tempfile
import unittest


class GpuEntryTests(unittest.TestCase):
    def test_conda_compiler_variables_do_not_leak_into_course_builds(self):
        source = Path(__file__).resolve().parents[1] / 'scripts/run_gpu.sh'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'scripts').mkdir()
            (root / 'configs').mkdir()
            entry = root / 'scripts/run_gpu.sh'
            entry.write_bytes(source.read_bytes())
            python = root / 'fake-python'
            python.write_text('#!/bin/sh\nprintf "%s\\n" "$CC" "$CXX"\n')
            python.chmod(0o755)
            (root / 'configs/gpu.env').write_text(f'export OPLAB_GPU_PYTHON={python}\n')
            inherited = os.environ.copy()
            inherited.update(CC='/conda/bin/cc', CXX='/conda/bin/c++')
            inherited.pop('OPLAB_CC', None)
            inherited.pop('OPLAB_CXX', None)
            for configured, expected in (
                ({}, ['/usr/bin/gcc', '/usr/bin/g++']),
                ({'OPLAB_CC': '/chosen/gcc', 'OPLAB_CXX': '/chosen/g++'},
                 ['/chosen/gcc', '/chosen/g++']),
            ):
                with self.subTest(configured=configured):
                    result = subprocess.run(['bash', str(entry), '--version'],
                                            env={**inherited, **configured},
                                            text=True, capture_output=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.splitlines(), expected)

    def test_personal_machine_settings_are_used_without_old_l40_paths(self):
        source = Path(__file__).resolve().parents[1] / 'scripts/run_gpu.sh'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'scripts').mkdir()
            (root / 'configs').mkdir()
            entry = root / 'scripts/run_gpu.sh'
            entry.write_bytes(source.read_bytes())
            python = root / 'fake-python'
            python.write_text('#!/bin/sh\nprintf "%s\\n" "$CUDA_VISIBLE_DEVICES" "$CUDA_HOME" "$TORCH_CUDA_ARCH_LIST" "$1"\n')
            python.chmod(0o755)
            (root / 'configs/gpu.env').write_text(
                f'export OPLAB_GPU_PYTHON={python}\n'
                'export CUDA_VISIBLE_DEVICES=GPU-allocated-device\n'
                'export CUDA_HOME=/usr/local/cuda-12.9\n'
                'export TORCH_CUDA_ARCH_LIST=12.0\n')
            result = subprocess.run(['bash', str(entry), '--version'],
                                    env=os.environ.copy(), text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines(),
                             ['GPU-allocated-device', '/usr/local/cuda-12.9', '12.0', '--version'])
