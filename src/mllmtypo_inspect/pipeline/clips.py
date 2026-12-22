"""Download WorldSense clips without downloading the whole dataset.

The videos are stored on Hugging Face in 11 zip files. A zip file ends with a
table of contents, so single clips can be fetched by position. `data/zip_index.json`
records which zip holds each clip.
"""

import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import IO, cast

from huggingface_hub import HfFileSystem

from mllmtypo_inspect.dataset import DATA_DIR

REPO = "honglyhly/WorldSense"
REVISION = "850b3266ff95b3949aa2cf30927c79a780964ec2"
ZIP_INDEX_FILE = DATA_DIR / "zip_index.json"


def _open_remote_zip(fs: HfFileSystem, zip_name: str) -> zipfile.ZipFile:
    remote_file = fs.open(f"datasets/{REPO}@{REVISION}/{zip_name}", "rb")
    # fs.open is typed as returning text or bytes; "rb" means bytes.
    return zipfile.ZipFile(cast(IO[bytes], remote_file))


def extract_clip(zf: zipfile.ZipFile, member: str, path: Path) -> None:
    """Extract one clip, via a .part file so an interrupted run leaves no broken clip."""
    partial = path.with_suffix(".part")
    with zf.open(member) as source, open(partial, "wb") as target:
        shutil.copyfileobj(source, target)
    partial.rename(path)


def fetch_clips(clip_ids: list[str], index: dict[str, dict], out_dir: Path) -> None:
    """Download the clips missing from out_dir, opening each zip at most once."""
    out_dir.mkdir(parents=True, exist_ok=True)

    missing_by_zip: defaultdict[str, list[str]] = defaultdict(list)
    for clip_id in clip_ids:
        if not (out_dir / f"{clip_id}.mp4").exists():
            missing_by_zip[index[clip_id]["zip"]].append(clip_id)

    fs = HfFileSystem()
    for zip_name, missing in sorted(missing_by_zip.items()):
        print(f"{zip_name}: fetching {len(missing)} clips")
        with _open_remote_zip(fs, zip_name) as zf:
            for clip_id in missing:
                extract_clip(zf, index[clip_id]["member"], out_dir / f"{clip_id}.mp4")


def load_zip_index() -> dict[str, dict]:
    with open(ZIP_INDEX_FILE, encoding="utf-8") as file:
        return json.load(file)
