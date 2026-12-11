from utils.paths import ROOT, read_json
from utils.image_io import read_image
from pathlib import Path
import numpy as np
import pytest
from core.lane_tracker import LaneCounter, CLASS_NAMES


MANIFEST = ROOT / Path("data", "evaluation_textured_v1", "manifest.json")


@pytest.mark.skipif(
    not MANIFEST.exists(), reason="texture fixture has not been downloaded"
)
def test_source_image_splits_and_all_lane_truth_crossings():
    manifest = read_json(MANIFEST)
    sources = {k: set(v["source_image_ids"]) for k, v in manifest["splits"].items()}
    assert not (
        sources["train"] & sources["val"]
        or sources["train"] & sources["test"]
        or sources["val"] & sources["test"]
    )
    for name, split in manifest["splits"].items():
        truth = read_json(Path(split["labels"]))
        counter = LaneCounter()
        for frame in truth["frames"]:
            tracks = []
            for obj in frame["objects"]:
                box = obj["xyxy"]
                assert 0 <= box[0] < box[2] <= truth["width"]
                assert 0 <= box[1] < box[3] <= truth["height"]
                assert obj["source_image_id"] in sources[name]
                tracks.append([*box, obj["track_id"], 1.0, obj["class_id"]])
            counter.update(
                np.asarray(tracks).reshape(-1, 7),
                frame["frame"],
                (truth["height"], truth["width"]),
            )
        assert len(counter.events) == len(truth["crossing_events"]) == 24
        expected = {
            (lane, cls): 0 for lane in counter.counts for cls in CLASS_NAMES.values()
        }
        for event in truth["crossing_events"]:
            expected[event["lane"], CLASS_NAMES[event["class_id"]]] += 1
        for lane, counts in counter.counts.items():
            for cls, count in counts.items():
                assert count == expected[lane, cls]


@pytest.mark.skipif(
    not MANIFEST.exists(), reason="texture fixture has not been downloaded"
)
def test_patches_preserve_source_box_aspect_ratio():
    manifest = read_json(MANIFEST)
    patches = manifest["patch_library"]["patches"]
    assert len({p["image_id"] for p in patches}) == len(patches)
    for p in patches:
        a = np.array(p["normalized_box"])
        b = np.array(p["box_in_patch"])
        assert (a[2:] > a[:2]).all() and (b[2:] > b[:2]).all()
        image = read_image(p["source_path"])
        height, width = image.shape[:2]
        source_ratio = (a[2] - a[0]) * width / ((a[3] - a[1]) * height)
        assert np.isclose((b[2] - b[0]) / (b[3] - b[1]), source_ratio)
        assert p["class_id"] in (2, 5, 7)
        assert Path(p["path"]).is_file()
