"""Small made-up video and sound files, so tests need no downloads."""

import shutil
import subprocess
from pathlib import Path

import pytest

# The shared CI workflow has no ffmpeg; media-tests.yml installs it and runs these tests.
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def make_clip(path: Path, seconds: int) -> None:
    """Create a small test-pattern video with a 440 Hz tone as its sound."""
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={seconds}:size=160x120:rate=10",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={seconds}",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def make_tone(path: Path, seconds: float) -> None:
    """Create a short 880 Hz tone to stand in for a speech file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=880:duration={seconds}",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
