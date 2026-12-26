"""Optional FFprobe metadata inspection; this module does not transcode video."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


def inspect_video(path: str | Path) -> dict[str, Any]:
    """Return basic stream/format metadata via ffprobe.

    Raises FileNotFoundError if the file is missing.
    Raises RuntimeError if ffprobe is unavailable or fails.
    This is metadata inspection only — not frame extraction or colorization.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    executable = shutil.which("ffprobe")
    if executable is None:
        raise RuntimeError("ffprobe was not found; install FFmpeg to inspect video")
    command = [
        executable,
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(source),
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {completed.stderr.strip() or completed.stdout}")
    return json.loads(completed.stdout)
