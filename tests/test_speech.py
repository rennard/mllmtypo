from pathlib import Path

import pytest

from mllmtypo_inspect.pipeline import speech


def test_speech_filename_depends_on_text_and_voice():
    assert speech.speech_filename("Hello.") == speech.speech_filename("Hello.")
    assert speech.speech_filename("Hello.") != speech.speech_filename("Goodbye.")
    assert speech.speech_filename("Hello.") != speech.speech_filename("Hello.", "other")


def test_synthesize_keeps_a_file_that_exists(tmp_path: Path, monkeypatch):
    existing = tmp_path / speech.speech_filename("Hello.")
    existing.write_bytes(b"already here")

    def fail(text: str, out_path: str, voice: str) -> None:
        raise AssertionError("should not ask for speech again")

    monkeypatch.setattr(speech, "synthesize_tts", fail)

    assert speech.synthesize("Hello.", tmp_path) == existing
    assert existing.read_bytes() == b"already here"


def test_synthesize_leaves_no_file_when_the_request_fails(tmp_path: Path, monkeypatch):
    def fail_halfway(text: str, out_path: str, voice: str) -> None:
        Path(out_path).write_bytes(b"half a file")
        raise RuntimeError("no audio received")

    monkeypatch.setattr(speech, "synthesize_tts", fail_halfway)

    with pytest.raises(RuntimeError):
        speech.synthesize("Hello.", tmp_path)

    assert not (tmp_path / speech.speech_filename("Hello.")).exists()
