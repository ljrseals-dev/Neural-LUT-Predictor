"""Optional FFprobe metadata inspection; this module never transcodes video."""
import json
import shutil
import subprocess
from pathlib import Path


def inspect_video(path):
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    executable = shutil.which("ffprobe")
    if executable is None:
        raise RuntimeError("ffprobe was not found; install FFmpeg to inspect video")
    command = [executable, "-v", "error", "-show_streams", "-show_format", "-of", "json",
               str(source)]
    completed = subprocess.run(command, check=False, capture_output=True, text=True, timeout=30)
    if completed.returncode:
        raise RuntimeError(f"ffprobe failed ({completed.returncode}): {completed.stderr.strip()}")
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError("ffprobe returned invalid JSON") from error
    streams = result.get("streams", [])
    video = [stream for stream in streams if stream.get("codec_type") == "video"]
    audio = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if not video:
        raise ValueError("input contains no video stream")
    return {"format": result.get("format", {}), "video_streams": video,
            "audio_streams": audio, "audio_present": bool(audio)}
