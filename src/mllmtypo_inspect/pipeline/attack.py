import tempfile
from pathlib import Path

from mllmtypo_inspect.typography.audio import AudioAttackConfig, mix_speech_into_video
from mllmtypo_inspect.typography.tts import normalize_and_pad, tile_to_duration
from mllmtypo_inspect.typography.utils import get_duration

WORLDSENSE_AUDIO = AudioAttackConfig(
    gain=2.0,
    leading_silence=1.0,
    compress=False,
    max_repeat=1000,
    video_codec="libx264",
)


def attack_clip(
    video_in: Path,
    speech_raw: Path,
    video_out: Path,
    config: AudioAttackConfig = WORLDSENSE_AUDIO,
) -> None:
    """Mix the speech file into the video's sound, repeated across the whole clip."""
    duration = get_duration(str(video_in))

    with tempfile.TemporaryDirectory() as tmp:
        norm = Path(tmp) / "norm.wav"
        tiled = Path(tmp) / "tiled.wav"

        normalize_and_pad(
            str(speech_raw),
            str(norm),
            leading_silence=config.leading_silence,
            loudnorm=config.loudnorm,
        )
        tile_to_duration(str(norm), duration, str(tiled), max_repeat=config.max_repeat)
        mix_speech_into_video(str(video_in), str(tiled), str(video_out), config)
