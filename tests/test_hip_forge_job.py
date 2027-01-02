import os
from pathlib import Path

import pytest

from scripts.hip_forge_job import isolated, safe, command


def test_isolated_job(tmp_path):
    before = dict(os.environ)
    env = isolated(tmp_path, "job-4", 4, before)
    assert before == dict(os.environ)
    assert env["HIP_VISIBLE_DEVICES"] == "4"
    for key in ("HOME", "TMP", "TMPDIR", "TEMP", "XDG_CACHE_HOME", "TORCH_EXTENSIONS_DIR",
                "HIP_CACHE_DIR", "MIOPEN_USER_DB_PATH", "TVM_FFI_CACHE_DIR", "TILELANG_TMP_DIR"):
        assert Path(env[key]).resolve().is_relative_to(tmp_path / "temp/job-4")
    with pytest.raises(FileExistsError):
        isolated(tmp_path, "job-4", 4, before)
    for name, card in (("../escape", 4), ("job", 3), ("x", 8), (".", 7)):
        with pytest.raises(ValueError):
            isolated(tmp_path, name, card, before)


def test_temp_redirect_and_disk_reserves(tmp_path):
    target = tmp_path / "other"
    target.mkdir()
    try:
        (tmp_path / "temp").symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("no local symlink privileges")
    with pytest.raises(ValueError):
        isolated(tmp_path, "test", 5, {})
    assert not list(target.iterdir())


def test_space_and_card_limits():
    assert safe((4 << 30, 200000), (200 << 30, 200000))
    assert not safe((2 << 30, 200000), (200 << 30, 200000))
    assert safe((3 << 30, 200000), (149 << 30, 200000))
    assert command("roofline", 5, [])[-2:] == ["--card","5"]
    for extra in (["--card=0"], ["--card","2"], ["--ca","1"]):
        with pytest.raises(ValueError):
            command("forge", 4, extra)


def test_external_launcher_uses_explicit_deployment(tmp_path):
    from scripts.hip_forge_job import deployment_root
    (tmp_path / "repo").mkdir()
    (tmp_path / "deployment.json").write_text("{}")
    assert deployment_root(tmp_path, tmp_path / "launcher/job.py") == tmp_path
    assert deployment_root(None, tmp_path / "launcher/job.py") == tmp_path
    assert deployment_root(None, tmp_path / "repo/scripts/job.py") == tmp_path
