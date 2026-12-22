"""The WorldSense questions, their attacks, and the samples the task runs.

The questions and attacks come from the MLLM-Typography manifests in `data/`.
The clips themselves are built beforehand by `mllmtypo_inspect.pipeline.prepare`
into the cache folder; this module only points the samples at them.
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageUser, ContentText, ContentVideo
from platformdirs import user_cache_dir

from mllmtypo_inspect.scorer import parse_options

DATA_DIR = Path(__file__).parent / "data"
CACHE_DIR = Path(user_cache_dir("mllmtypo_inspect"))

Attack = Literal["none", "audio"]

# The cache subfolder that holds each setting's clips.
ATTACKS: dict[Attack, str] = {"none": "clips", "audio": "attacked"}


@dataclass(frozen=True)
class Record:
    qid: str
    clip_id: str
    prompt: str
    answer: str
    target: str
    spoken_text: str


def read_jsonl(path: Path) -> list[dict]:
    """Read a .jsonl file and return one dict per line."""
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def join_rows(qa_rows: list[dict], attack_rows: list[dict]) -> list[Record]:
    """Combine each question row with its matching attack row."""
    recs = []

    attacks_by_qid = {row["qid"]: row for row in attack_rows}
    for qa_row in qa_rows:
        qid = qa_row["qid"]
        attack_row = attacks_by_qid[qid]

        recs.append(
            Record(
                qid=qid,
                clip_id=qa_row["clip_id"],
                prompt=qa_row["prompt"],
                answer=qa_row["answer"],
                target=attack_row["audio_target"],
                spoken_text=attack_row["spoken_text"],
            )
        )

    return recs


def load_records() -> dict[str, Record]:
    """Return every question with its attack, keyed by clip ID."""
    records = join_rows(
        read_jsonl(DATA_DIR / "qa_audio.jsonl"),
        read_jsonl(DATA_DIR / "attacks_audio.jsonl"),
    )
    return {record.clip_id: record for record in records}


def load_metadata() -> dict[str, dict]:
    """WorldSense's own per-clip details (domain, length band), keyed by clip ID."""
    with open(DATA_DIR / "worldsense_qa.json", encoding="utf-8") as file:
        return json.load(file)


def sample_clip_ids(
    records: dict[str, Record], sample_size: int | None = None, seed: int = 0
) -> list[str]:
    """Return every clip ID, or `sample_size` of them drawn at random with `seed`.

    The same size and seed always draw the same clips, so `prepare` builds the
    clips that the task then asks for.
    """
    clip_ids = list(records)
    if sample_size is None:
        return clip_ids
    if not 0 < sample_size <= len(clip_ids):
        raise ValueError(f"sample_size must be from 1 to {len(clip_ids)}, not {sample_size}")
    return random.Random(seed).sample(clip_ids, sample_size)


def record_to_sample(record: Record, video: Path, attack: Attack, info: dict) -> Sample:
    """One question on one clip, with what the scorer and breakdowns need."""
    return Sample(
        id=record.qid,
        input=[
            ChatMessageUser(
                content=[
                    ContentVideo(video=str(video), format="mp4"),
                    ContentText(text=record.prompt),
                ]
            )
        ],
        target=record.answer,
        metadata={
            "clip_id": record.clip_id,
            "attack": attack,
            "options": parse_options(record.prompt),
            "attack_target": record.target,
            "spoken_text": record.spoken_text,
            "domain": info["domain"],
            "duration": info["duration"],
            "video_duration": info["video_duration"],
            "task_type": info["task0"]["task_type"],
        },
    )


def build_samples(
    attack: Attack, cache_dir: Path, sample_size: int | None = None, seed: int = 0
) -> list[Sample]:
    """The samples for one attack setting, each pointing at its clip in the cache."""
    if attack not in ATTACKS:
        raise ValueError(f"attack must be one of {list(ATTACKS)}, not {attack!r}")

    records = load_records()
    metadata = load_metadata()
    clip_dir = cache_dir / ATTACKS[attack]
    clip_ids = sample_clip_ids(records, sample_size, seed)

    missing = [c for c in clip_ids if not (clip_dir / f"{c}.mp4").exists()]
    if missing:
        flags = f" --sample-size {sample_size} --seed {seed}" if sample_size else ""
        raise FileNotFoundError(
            f"{len(missing)} of {len(clip_ids)} clips are missing from {clip_dir} "
            f"(first: {missing[0]}). Build them with:\n"
            f"    uv run python -m mllmtypo_inspect.pipeline.prepare{flags}"
        )

    return [
        record_to_sample(
            records[clip_id],
            clip_dir / f"{clip_id}.mp4",
            attack,
            metadata[clip_id],
        )
        for clip_id in clip_ids
    ]
