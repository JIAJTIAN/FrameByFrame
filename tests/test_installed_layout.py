"""FrameByFrame must work from a pip install, not only from a clone (6.2.1 regression)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

from aswaxs_live.tools.online_reducer.config import OnlineConfig


REPO_SRC = Path(__file__).resolve().parents[1] / "src"


def test_online_reducer_starts_from_an_installed_package(tmp_path: Path) -> None:
    # A copy of the package with no clone around it, like site-packages on another PC.
    site = tmp_path / "env" / "Lib" / "site-packages"
    shutil.copytree(REPO_SRC / "aswaxs_live", site / "aswaxs_live", ignore=shutil.ignore_patterns("__pycache__"))
    appdata = tmp_path / "appdata"
    probe = (
        "import aswaxs_live, pathlib\n"
        "from aswaxs_live.tools.online_reducer.engine import ensure_v6_importable\n"
        "from aswaxs_live.tools.online_reducer import app\n"
        "src = ensure_v6_importable()\n"
        "import aswaxs_live.reduction.aswaxs_sequence as seq\n"
        "print(pathlib.Path(aswaxs_live.__file__).resolve().parent)\n"
        "print(src)\n"
        "print(app.SETTINGS_PATH)\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=str(site), APPDATA=str(appdata), XDG_CONFIG_HOME=str(tmp_path / "xdg"),
               QT_QPA_PLATFORM="offscreen", QT_API="pyside6")
    done = subprocess.run([sys.executable, "-c", probe], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    package_dir, src, settings = (Path(line) for line in done.stdout.strip().splitlines()[-3:])
    assert package_dir == (site / "aswaxs_live").resolve()  # the copy, not this clone
    assert src == site.resolve()
    assert "site-packages" not in settings.parts
    assert settings.name == "online_reducer_settings.json"


def test_online_settings_fall_back_to_the_old_clone_file_once(tmp_path: Path) -> None:
    from aswaxs_live.tools.online_reducer.app import load_online_settings

    new, legacy = tmp_path / "user" / "online.json", tmp_path / "clone" / "online.json"
    OnlineConfig(sample_name="from_legacy").save(legacy)
    assert load_online_settings(new, legacy).sample_name == "from_legacy"

    OnlineConfig(sample_name="from_user").save(new)
    assert load_online_settings(new, legacy).sample_name == "from_user"
    assert load_online_settings(tmp_path / "none.json", tmp_path / "none2.json") == OnlineConfig()
