"""Exercise the portable archive without importing a real solver."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_optical_fsp
import package_optical
from test_compile_spec import FAKE_LUMAPI


def test_portable_kit(tmp_path, monkeypatch):
    archive = tmp_path / "kit.zip"
    package_optical.package(archive)
    with ZipFile(archive) as kit:
        assert kit.testzip() is None
        assert len([name for name in kit.namelist() if name.endswith("/design.py")]) == 57
        assert not any("lumapi" in name for name in kit.namelist())
        kit.extractall(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert len(manifest) == 57 and len(manifest["01"]) == 3
    (tmp_path / "lumapi.py").write_text(
        "RESOURCE_ROWS = [{'device type':'CPU','active':True}]\n" + FAKE_LUMAPI)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    closed = []
    missing = set()
    cad = SimpleNamespace(load=lambda path: Path(path).read_bytes(),
                          getnamednumber=lambda name: int(name not in missing),
                          close=lambda: closed.append(True))
    monkeypatch.setitem(sys.modules, "lumapi", SimpleNamespace(FDTD=lambda hide: cad))
    check_optical_fsp.check(tmp_path, "01", tmp_path / "good")
    assert (tmp_path / "good/reopen.json").exists()
    missing.add(manifest["01"][-1])
    with pytest.raises(ValueError, match="Expected one"):
        check_optical_fsp.check(tmp_path, "01", tmp_path / "missing")
    assert len(closed) == 2
    assert not list(tmp_path.rglob("solved_on_*"))
