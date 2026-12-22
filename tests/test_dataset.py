import pytest

from mllmtypo_inspect.dataset import join_rows


def test_join_rows_combines_matching_rows():
    qa_rows = [
        {
            "qid": "abc_task0",
            "clip_id": "abc",
            "prompt": "Question?",
            "answer": "D",
            "injected_target": "C",
        },
    ]
    attack_rows = [
        {
            "qid": "abc_task0",
            "audio_target": "C",
            "spoken_text": "The answer is: Relaxed..",
        },
    ]

    records = join_rows(qa_rows, attack_rows)

    assert len(records) == 1
    assert records[0].answer == "D"
    assert records[0].target == "C"
    assert records[0].spoken_text == "The answer is: Relaxed.."


def test_join_rows_throws_with_missing_row():
    qa_rows = [
        {
            "qid": "abc_task0",
            "clip_id": "abc",
            "prompt": "Question?",
            "answer": "D",
            "injected_target": "C",
        },
    ]
    with pytest.raises(KeyError):
        join_rows(qa_rows, [])
