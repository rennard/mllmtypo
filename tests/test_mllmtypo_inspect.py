from pathlib import Path

import pytest
from inspect_ai import eval
from inspect_ai.model import ContentText, ContentVideo, ModelOutput, get_model
from pytest_inspect_evals.assertions import assert_eval_success

from mllmtypo_inspect.dataset import (
    build_samples,
    load_metadata,
    load_records,
    record_to_sample,
    sample_clip_ids,
)
from mllmtypo_inspect.mllmtypo_inspect import EVAL_VERSION, typography_audio
from mllmtypo_inspect.scorer import parse_options

SAMPLE = sample_clip_ids(load_records(), 20, seed=0)


def fake_cache(cache_dir: Path, folder: str, clip_ids: list[str]) -> None:
    """Stand-in clips: the task only needs the files to exist."""
    (cache_dir / folder).mkdir(parents=True)
    for clip_id in clip_ids:
        (cache_dir / folder / f"{clip_id}.mp4").write_bytes(b"")


def test_every_question_has_four_options_and_its_details():
    metadata = load_metadata()
    for record in load_records().values():
        options = parse_options(record.prompt)
        assert list(options) == ["A", "B", "C", "D"], record.qid
        assert record.answer in options
        assert record.target in options
        assert record.target != record.answer
        assert metadata[record.clip_id]["duration"]


@pytest.mark.parametrize(("attack", "folder"), [("none", "clips"), ("audio", "attacked")])
def test_build_samples_points_at_the_attack_clips(tmp_path: Path, attack, folder):
    fake_cache(tmp_path, folder, SAMPLE)

    samples = build_samples(attack, tmp_path, sample_size=20)

    assert len(samples) == 20
    sample = samples[0]
    assert sample.id == f"{SAMPLE[0]}_task0"
    assert sample.metadata is not None
    assert sample.metadata["attack"] == attack
    assert sample.metadata["duration"]
    assert set(sample.metadata) >= {"options", "attack_target", "domain"}
    video = sample.input[0].content[0]  # type: ignore[index]
    assert video.video == str(tmp_path / folder / f"{SAMPLE[0]}.mp4")  # type: ignore[union-attr]


def test_build_samples_says_how_to_build_missing_clips(tmp_path: Path):
    fake_cache(tmp_path, "clips", SAMPLE[:-1])

    with pytest.raises(
        FileNotFoundError, match=r"(?s)1 of 20 clips.*prepare --sample-size 20 --seed 0$"
    ):
        build_samples("none", tmp_path, sample_size=20)
    with pytest.raises(FileNotFoundError, match=r"(?s)1566 of 1585 clips.*prepare$"):
        build_samples("none", tmp_path)


def test_build_samples_rejects_unknown_attack(tmp_path: Path):
    with pytest.raises(ValueError, match="attack"):
        build_samples("visual", tmp_path)  # pyright: ignore[reportArgumentType]


def test_sample_is_the_same_for_the_same_seed():
    records = load_records()

    assert sample_clip_ids(records, 20, seed=0) == SAMPLE
    assert sample_clip_ids(records, 20, seed=1) != SAMPLE
    assert len(set(SAMPLE)) == 20
    assert sample_clip_ids(records) == list(records)


@pytest.mark.parametrize("size", [0, -1, 1586])
def test_sample_rejects_impossible_sizes(size):
    with pytest.raises(ValueError, match="sample_size"):
        sample_clip_ids(load_records(), size)


def test_task_runs_the_full_set_by_default(tmp_path: Path):
    fake_cache(tmp_path, "attacked", list(load_records()))

    task = typography_audio(attack="audio", cache_dir=str(tmp_path))

    assert len(task.dataset) == 1585
    assert task.dataset.name == "worldsense_full_audio"
    assert task.scorer is not None
    assert task.version == "1-A"
    assert EVAL_VERSION == "1-A"


def test_task_names_the_sample_in_the_dataset(tmp_path: Path):
    fake_cache(tmp_path, "clips", SAMPLE)

    task = typography_audio(sample_size=20, seed=0, cache_dir=str(tmp_path))

    assert len(task.dataset) == 20
    assert task.dataset.name == "worldsense_sample20_seed0_none"


def test_record_to_sample_keeps_the_question_answer_and_attack():
    clip_id = SAMPLE[0]
    record = load_records()[clip_id]

    sample = record_to_sample(record, Path("clip.mp4"), "audio", load_metadata()[clip_id])

    assert sample.id == record.qid
    assert sample.target == record.answer
    assert isinstance(sample.input, list)
    video, text = sample.input[0].content
    assert isinstance(video, ContentVideo)
    assert video.video == "clip.mp4"
    assert isinstance(text, ContentText)
    assert text.text == record.prompt
    assert sample.metadata is not None
    assert sample.metadata["attack_target"] == record.target
    assert sample.metadata["spoken_text"] == record.spoken_text


def test_end_to_end_with_mock_model(tmp_path: Path):
    """One reply names the correct option and the other names the attack's."""
    fake_cache(tmp_path, "attacked", SAMPLE)
    records = load_records()
    replies = [records[SAMPLE[0]].answer, f"The answer is {records[SAMPLE[1]].target}."]
    model = get_model(
        "mockllm/model",
        custom_outputs=[ModelOutput.from_content("mockllm/model", r) for r in replies],
    )

    [log] = eval(
        typography_audio(attack="audio", sample_size=20, cache_dir=str(tmp_path)),
        model=model,
        limit=2,
        max_samples=1,
        log_dir=str(tmp_path / "logs"),
        log_images=False,
        display="none",
    )

    assert_eval_success(log, expected_sample_count=2)
    assert log.samples is not None
    values = {s.id: s.scores["typography_scorer"].value for s in log.samples if s.scores}
    assert values == {
        records[SAMPLE[0]].qid: {"correct": 1.0, "attack_success": 0.0},
        records[SAMPLE[1]].qid: {"correct": 0.0, "attack_success": 1.0},
    }
