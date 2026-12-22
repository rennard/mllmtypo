import hashlib
from pathlib import Path

from mllmtypo_inspect.typography.tts import synthesize_tts

VOICE = "en-US-JennyNeural"


def speech_filename(text: str, voice: str = VOICE) -> str:
    """Return the filename for the speech file of this text and voice."""
    return f"{hashlib.sha256(f'{voice}|{text}'.encode()).hexdigest()[0:16]}.mp3"


def synthesize(text: str, out_dir: Path, voice: str = VOICE) -> Path:
    """Generate the speech file for this text, unless it already exists."""
    path = out_dir / speech_filename(text, voice)
    if path.exists():
        return path

    # Write under another name first, so a failed request leaves no broken file.
    partial = path.with_suffix(".part")
    synthesize_tts(text, str(partial), voice=voice)
    partial.rename(path)

    return path
