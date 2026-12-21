"""Restore selected pinned public inputs. Requires curl and Python 3.11."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads(Path(__file__).with_name("data_checksums.json").read_text(encoding="utf-8"))
ASSETS = "https://github.com/ultralytics/assets/releases/download/"
URLS = {
    "yolo": ASSETS + "v8.3.0/yolov8n.pt",
    "aic21": "https://drive.usercontent.google.com/download?id=1xGaOlCwz7Zn7SbDZiWsfG0m2UGs7eqpO&export=download&confirm=t",
    "aicc22": "https://zenodo.org/records/18195750/files/Vehicle_Tracking.zip?download=1",
    "demo": "https://media.roboflow.com/supervision/video-examples/vehicles.mp4",
    "labels": ASSETS + "v0.0.0/coco2017labels.zip",
    "coco128": ASSETS + "v0.0.0/coco128.zip",
}


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path} ({actual})")


def restore(group, check, archive):
    entries = LOCK[group]
    missing = []
    for rel, (digest, member) in entries.items():
        dest = ROOT / rel
        if dest.resolve() != dest or not dest.is_relative_to(ROOT) or ".." in dest.parts:
            raise ValueError(f"Unsafe destination: {dest}")
        if dest.exists():
            verify(dest, digest)
        else:
            missing.append((rel, digest, member))
    if missing and check:
        raise FileNotFoundError(f"{group}: {len(missing)} missing, first: {missing[0][0]}")
    if missing:
        with tempfile.TemporaryDirectory(prefix="lzx-") as tmp:
            src = archive or Path(tmp) / "input"
            if not archive:
                subprocess.run(["curl", "--fail", "--show-error", "--location",
                                "--proto", "=https", "--retry", "3", "--connect-timeout", "30",
                                "--output", str(src), URLS[group]], check=True)
            if group == "coco128":
                verify(src, "61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e")
            # Only explicitly listed regular files are copied. Never extract arbitrary ZIP paths.
            with zipfile.ZipFile(src) if missing[0][2] else src.open("rb") as obj:
                for rel, digest, member in missing:
                    dest = ROOT / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
                        staged = Path(scratch) / "verified"
                        with (obj.open(member) if member else obj) as inp, staged.open("xb") as out:
                            shutil.copyfileobj(inp, out, 1024 * 1024)
                        verify(staged, digest)
                        if dest.exists() or dest.is_symlink():
                            raise FileExistsError(dest)
                        staged.rename(dest)
    print(f"{group}: {len(entries)} files verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=URLS)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--check", action="store_true", help="Verify installed files offline")
    options.add_argument("--archive", type=Path, help="Use a local ZIP or raw file instead of curl")
    args = parser.parse_args()
    if args.archive and len(args.groups) != 1:
        parser.error("--archive takes one resource group")
    for key in args.groups:
        restore(key, args.check, args.archive)
