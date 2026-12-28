"""Offline host-entrypoint check, also exercised by Windows/Linux Python CI."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")
def test_dsh_preflight_and_child_path(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Test requires installed FFmpeg and FFprobe")
    # Explicit media directory: host finds the binaries and passes the selected
    # path to the actual Python subprocess, without an API request.
    media_dir = Path(shutil.which("ffmpeg")).parent
    if not (media_dir / ("ffprobe.exe" if os.name == "nt" else "ffprobe")).exists():
        pytest.skip("Integration fixture requires co-located FFmpeg/FFprobe")
    stub = tmp_path / "entry with spaces.py"
    stub.write_text(
        "import json, subprocess\n"
        "for name in ['ffmpeg','ffprobe']:\n"
        "    subprocess.run([name, '-version'], stdout=subprocess.DEVNULL, "
        "stderr=subprocess.DEVNULL, check=True)\n"
        "print(json.dumps({'video': {'source':'local'}, 'duration_s':1}))\n",
        encoding="utf-8",
    )
    js = """
    import { apply } from './dsh/index.js'
    const tools=[]
    apply({tools:{register:t=>tools.push(t)}},{pythonPath:process.env.TEST_PYTHON,scriptPath:process.env.TEST_SCRIPT})
    const value=await tools[0].execute({target:'clip.mp4',hybrid:true,level:'l2',privacyMode:'remote_visual'},{})
    console.log(JSON.stringify(value))
    """
    env = dict(os.environ, VIDEO_UNDERSTAND_FFMPEG_DIR=str(media_dir),
               TEST_PYTHON=sys.executable, TEST_SCRIPT=str(stub))
    result = subprocess.run(
        ["node", "--input-type=module", "-e", js], cwd=ROOT, env=env,
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["duration_s"] == 1
    # No fallback to an unrelated installation when the explicit path is invalid.
    env["VIDEO_UNDERSTAND_FFMPEG_DIR"] = str(tmp_path / "missing")
    failed = subprocess.run(
        ["node", "--input-type=module", "-e", js], cwd=ROOT, env=env,
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
    )
    assert failed.returncode != 0
    assert "FFmpeg" in failed.stderr and "FFprobe" in failed.stderr
