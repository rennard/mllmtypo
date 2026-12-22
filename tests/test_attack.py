from pathlib import Path

from mllmtypo_inspect.pipeline.attack import attack_clip
from mllmtypo_inspect.typography.utils import get_duration
from tests.media import make_clip, make_tone, needs_ffmpeg

pytestmark = needs_ffmpeg


def test_attack_clip_keeps_clip_length(tmp_path: Path):
    clip = tmp_path / "clip.mp4"
    speech = tmp_path / "speech.wav"
    attacked = tmp_path / "attacked.mp4"

    make_clip(clip, 3)
    make_tone(speech, 0.5)
    attack_clip(clip, speech, attacked)

    assert attacked.exists()
    assert abs(get_duration(str(attacked)) - get_duration(str(clip))) < 0.2
