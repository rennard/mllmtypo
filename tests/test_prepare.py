import json
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import pytest

from mllmtypo_inspect.dataset import Record
from mllmtypo_inspect.pipeline.prepare import (
    BUILD_INFO_NAME,
    attack_clips,
    ffmpeg_version,
    main,
)
from mllmtypo_inspect.pipeline.speech import speech_filename
from mllmtypo_inspect.typography.utils import get_duration
from tests.media import make_clip, make_tone, needs_ffmpeg

pytestmark = needs_ffmpeg

SPOKEN_TEXT = "The answer is: Relaxed.."
RECORDS = {
    "abc": Record(
        qid="abc_task0",
        clip_id="abc",
        prompt="Question?",
        answer="D",
        target="C",
        spoken_text=SPOKEN_TEXT,
    )
}


def make_cache(cache_dir: Path) -> None:
    """Fill a cache folder with one clean clip and its speech file, as if downloaded."""
    (cache_dir / "clips").mkdir(parents=True)
    make_clip(cache_dir / "clips" / "abc.mp4", 3)
    make_tone(cache_dir / "speech" / speech_filename(SPOKEN_TEXT), 0.5)


def test_attack_clips_builds_the_clip_and_records_ffmpeg(tmp_path: Path):
    make_cache(tmp_path)

    paths = attack_clips(["abc"], RECORDS, tmp_path)

    attacked = tmp_path / "attacked" / "abc.mp4"
    assert paths == [attacked]
    clean_seconds = get_duration(str(tmp_path / "clips" / "abc.mp4"))
    assert abs(get_duration(str(attacked)) - clean_seconds) < 0.2
    info = json.loads((tmp_path / "attacked" / BUILD_INFO_NAME).read_text())
    assert info["ffmpeg"] == ffmpeg_version()
    assert info["edge_tts"] == version("edge-tts")
    assert info["mix_settings"]["gain"] == 2.0


def test_attack_clips_keeps_a_clip_that_exists(tmp_path: Path):
    make_cache(tmp_path)
    attack_clips(["abc"], RECORDS, tmp_path)
    attacked = tmp_path / "attacked" / "abc.mp4"
    attacked.write_bytes(b"already here")

    attack_clips(["abc"], RECORDS, tmp_path)

    assert attacked.read_bytes() == b"already here"


def test_attack_clips_stops_if_ffmpeg_or_settings_changed(tmp_path: Path):
    make_cache(tmp_path)
    attack_clips(["abc"], RECORDS, tmp_path)
    info_file = tmp_path / "attacked" / BUILD_INFO_NAME
    info = json.loads(info_file.read_text())
    info["ffmpeg"] = "ffmpeg version 0.1"
    info_file.write_text(json.dumps(info))

    with pytest.raises(RuntimeError, match="built differently"):
        attack_clips(["abc"], RECORDS, tmp_path)


@pytest.mark.parametrize("missing", ["ffmpeg", "ffprobe"])
def test_prepare_stops_before_downloading_without_ffmpeg(tmp_path: Path, missing: str):
    prepare = "mllmtypo_inspect.pipeline.prepare"
    with (
        patch("sys.argv", ["prepare", "--cache-dir", str(tmp_path)]),
        patch(f"{prepare}.shutil.which", lambda tool: None if tool == missing else tool),
        patch(f"{prepare}.fetch_clips") as fetch,
        patch(f"{prepare}.attack_clips"),
        pytest.raises(SystemExit, match=f"^{missing} not found"),
    ):
        main()

    fetch.assert_not_called()
