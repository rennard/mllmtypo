import zipfile
from pathlib import Path
from unittest.mock import patch

from mllmtypo_inspect.pipeline.clips import fetch_clips


def test_fetch_clips_skips_existing_and_opens_each_needed_zip_once(tmp_path: Path):
    index = {
        "abc": {"zip": "0.zip", "member": "videos/abc.mp4"},
        "def": {"zip": "1.zip", "member": "videos/def.mp4"},
        "ghi": {"zip": "0.zip", "member": "videos/ghi.mp4"},
        "xyz": {"zip": "2.zip", "member": "videos/xyz.mp4"},
    }
    for clip_id, entry in index.items():
        with zipfile.ZipFile(tmp_path / entry["zip"], "a") as zf:
            zf.writestr(entry["member"], f"{clip_id} contents")
    out_dir = tmp_path / "clips"
    out_dir.mkdir()
    (out_dir / "xyz.mp4").write_bytes(b"already here")

    opened = []

    def open_local_zip(_fs: object, zip_name: str) -> zipfile.ZipFile:
        opened.append(zip_name)
        return zipfile.ZipFile(tmp_path / zip_name)

    with (
        patch("mllmtypo_inspect.pipeline.clips.HfFileSystem"),
        patch("mllmtypo_inspect.pipeline.clips._open_remote_zip", open_local_zip),
    ):
        fetch_clips(["abc", "def", "ghi", "xyz"], index, out_dir)

    assert opened == ["0.zip", "1.zip"]
    assert {path.name: path.read_bytes() for path in out_dir.iterdir()} == {
        "abc.mp4": b"abc contents",
        "def.mp4": b"def contents",
        "ghi.mp4": b"ghi contents",
        "xyz.mp4": b"already here",
    }
