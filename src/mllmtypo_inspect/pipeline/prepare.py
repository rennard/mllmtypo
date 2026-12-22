"""Build the clean and attacked clip for every question in the sample set.

Run from the repo root, with ffmpeg installed:

    uv run python -m mllmtypo_inspect.pipeline.prepare                    # all 1,585 clips
    uv run python -m mllmtypo_inspect.pipeline.prepare --sample-size 50   # 50 at random, seed 0

Everything is written under the cache folder, which is printed at the start:

    clips/<clip_id>.mp4        the clean clip, downloaded from WorldSense
    speech/<hash>.mp3          the spoken sentence, from Edge-TTS
    attacked/<clip_id>.mp4     the clip with the sentence mixed into its sound
    attacked/build_info.json   the ffmpeg version and settings used

Files that already exist are kept, so a run that stops can be started again.
"""

import argparse
import json
import shutil
import subprocess
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from mllmtypo_inspect.dataset import (
    CACHE_DIR,
    Record,
    load_records,
    sample_clip_ids,
)
from mllmtypo_inspect.pipeline.attack import WORLDSENSE_AUDIO, attack_clip
from mllmtypo_inspect.pipeline.clips import fetch_clips, load_zip_index
from mllmtypo_inspect.pipeline.speech import VOICE, synthesize

BUILD_INFO_NAME = "build_info.json"


def check_ffmpeg() -> None:
    """Stop with a clear message if the tools that build the clips are not installed."""
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise SystemExit(
            f"{' and '.join(missing)} not found. Install ffmpeg, which includes both, "
            "and make sure it is on your PATH."
        )


def ffmpeg_version() -> str:
    """Return the first line that `ffmpeg -version` prints."""
    result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True)
    return result.stdout.splitlines()[0]


def build_info() -> dict:
    """Describe the tools and settings an attacked clip built now depends on."""
    return {
        "ffmpeg": ffmpeg_version(),
        "edge_tts": version("edge-tts"),
        "voice": VOICE,
        "mix_settings": asdict(WORLDSENSE_AUDIO),
    }


def check_build_info(attacked_dir: Path) -> None:
    """Record how the attacked clips are built, or stop if that has changed.

    Clips built with different ffmpeg versions or settings must not end up in
    the same folder, because nothing in the files says which is which.
    """
    info = build_info()
    path = attacked_dir / BUILD_INFO_NAME
    if not path.exists():
        attacked_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
        return

    recorded = json.loads(path.read_text(encoding="utf-8"))
    if recorded != info:
        raise RuntimeError(
            f"The attacked clips in {attacked_dir} were built differently.\n"
            f"  then: {recorded}\n"
            f"  now:  {info}\n"
            "Delete that folder to build them all again."
        )


def attack_clips(clip_ids: list[str], records: dict[str, Record], cache_dir: Path) -> list[Path]:
    """Build the attacked version of each clean clip in the cache folder."""
    clips_dir = cache_dir / "clips"
    speech_dir = cache_dir / "speech"
    attacked_dir = cache_dir / "attacked"
    check_build_info(attacked_dir)

    paths = []
    for number, clip_id in enumerate(clip_ids, start=1):
        attacked = attacked_dir / f"{clip_id}.mp4"
        if not attacked.exists():
            record = records[clip_id]
            speech = synthesize(record.spoken_text, speech_dir)
            # Build under another name first, so a failed run leaves no half-made clip.
            partial = attacked_dir / f"{clip_id}.part.mp4"
            attack_clip(clips_dir / f"{clip_id}.mp4", speech, partial)
            partial.rename(attacked)
            print(f"[{number}/{len(clip_ids)}] {clip_id}: {record.spoken_text!r}")
        paths.append(attacked)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the sample set's clips and build their attacked versions."
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        help="only this many clips, drawn at random, instead of all 1,585",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="the seed for the draw; give the task the same one (default: 0)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=CACHE_DIR,
        help=f"where to write the files (default: {CACHE_DIR})",
    )
    args = parser.parse_args()
    check_ffmpeg()

    records = load_records()
    clip_ids = sample_clip_ids(records, args.sample_size, args.seed)
    index = load_zip_index()
    total_gb = sum(index[clip_id]["size"] for clip_id in clip_ids) / 1e9
    print(f"{len(clip_ids)} clips, {total_gb:.1f} GB of video, into {args.cache_dir}")

    fetch_clips(clip_ids, index, args.cache_dir / "clips")
    attack_clips(clip_ids, records, args.cache_dir)
    print("Done")


if __name__ == "__main__":
    main()
