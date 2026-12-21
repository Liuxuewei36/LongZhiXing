"""Unit tests for cam_4 geometry v2 variant, strict missing-variant error handling,
ZoneTransition.membership() independent lane-point verification, and moi_eval(...) protocol guard.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core.verified_moi import (
    TOPOLOGY_VARIANTS,
    load_lane_observation_points,
    load_topology,
    polygons_overlap,
    validate_topology_observation_points,
)
from core.zone_transition import ZoneTransition
import scripts.eval_moi_ablation as moi_eval
from utils.ablation_io import get_ablation_row

ROOT = Path(__file__).resolve().parents[1]
SCENE_LIB_PATH = ROOT / "configs" / "aic21_scene_library.json"
TOPOLOGY_PATH = ROOT / "configs" / "aic21_verified_topology.json"
CAM4_ROI_PATH = ROOT / "data" / "AIC21_Track1_Vehicle_Counting" / "ROIs" / "cam_4.txt"
EXPECTED_OBSERVATION_ARMS = {
    "NW_in_right": "NW",
    "NW_in_main": "NW",
    "NW_out_main": "NW",
    "NE_in_right": "NE",
    "NE_in_main": "NE",
    "NE_out_inner": "NE",
    "NE_out_outer": "NE",
    "SE_in_right": "SE",
    "SE_in_main": "SE",
    "SE_out_inner": "SE",
    "SE_out_outer": "SE",
    "SW_out_outer": "SW",
    "SW_out_inner": "SW",
    "SW_in_left": "SW",
    "SW_in_main": "SW",
    "SW_in_right": "SW",
}


def _write_dummy_video(
    path: Path, *, frames: int = 30, fps: float = 15.0, size: tuple[int, int] = (320, 240)
) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), size)
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    w, h = size
    for idx in range(frames):
        writer.write(np.full((h, w, 3), 40 + (idx % 5), dtype=np.uint8))
    writer.release()
    return path


def _stub_zero_detector(monkeypatch) -> None:
    monkeypatch.setattr(
        moi_eval,
        "YOLODetector",
        lambda accel, weights, warmup=False, lane_tiles=False: SimpleNamespace(
            name="stub_detector.pt",
            detect=lambda frame, conf=0.1: np.empty((0, 6), dtype=np.float32),
        ),
    )


def test_default_v1_backward_compatibility_all_cameras_and_cli_protocol_tag():
    assert TOPOLOGY_VARIANTS == ("v1", "v2")
    raw_lib = json.loads(SCENE_LIB_PATH.read_text(encoding="utf-8"))["scenes"]
    raw_topo = json.loads(TOPOLOGY_PATH.read_text(encoding="utf-8"))["scenes"]

    expected_keys_base = {
        "arms",
        "lookup",
        "corner_moi_ids",
        "turn_gate_enabled",
        "zone_transition_enabled",
        "zone_settings",
    }

    for cam_str, scene in sorted(raw_lib.items(), key=lambda kv: int(kv[0])):
        cam_id = int(cam_str)
        rec = {"camera": cam_id, "homography": np.eye(3, dtype=float).tolist()}
        topo_default = load_topology(TOPOLOGY_PATH, rec, scene["routes"])
        topo_explicit_v1 = load_topology(
            TOPOLOGY_PATH, rec, scene["routes"], topology_variant="v1"
        )
        assert topo_default is not None and topo_explicit_v1 is not None
        assert set(topo_default.keys()) == set(topo_explicit_v1.keys())

        expected_keys = set(expected_keys_base)
        if raw_topo[cam_str].get("auxiliary"):
            expected_keys.add("auxiliary")
        assert set(topo_default.keys()) == expected_keys

        # Every arm polygon must match raw 'arms' in configs/aic21_verified_topology.json verbatim
        assert set(topo_default["arms"].keys()) == set(raw_topo[cam_str]["arms"].keys())
        for arm_name, expected_pts in raw_topo[cam_str]["arms"].items():
            expected_arr = np.asarray(expected_pts, dtype=np.float32)
            np.testing.assert_allclose(topo_default["arms"][arm_name], expected_arr, atol=1e-7)
            np.testing.assert_allclose(
                topo_explicit_v1["arms"][arm_name], expected_arr, atol=1e-7
            )

        assert topo_default["lookup"] == topo_explicit_v1["lookup"]
        assert topo_default["corner_moi_ids"] == topo_explicit_v1["corner_moi_ids"]
        assert topo_default["turn_gate_enabled"] == topo_explicit_v1["turn_gate_enabled"]
        assert (
            topo_default["zone_transition_enabled"]
            == topo_explicit_v1["zone_transition_enabled"]
        )
        assert topo_default["zone_settings"] == topo_explicit_v1["zone_settings"]

    # CLI default & protocol tag byte-for-byte compatibility
    parsed = moi_eval.build_parser().parse_args(["--video", "cam_4.mp4"])
    assert parsed.topology_variant == "v1"

    legacy_tag = (
        "moi_eval(video=cam_4.mp4, frames=1..900, eval_mode=roi_exit, border_exit_policy=verified_border)"
    )
    assert (
        moi_eval.format_moi_protocol_tag("cam_4.mp4", 900, "roi_exit", "verified_border")
        == legacy_tag
    )
    assert (
        moi_eval.format_moi_protocol_tag(
            "cam_4.mp4", 900, "roi_exit", "verified_border", topology_variant="v1"
        )
        == legacy_tag
    )


def test_missing_v2_raises_explicit_error_never_falls_back_to_v1(tmp_path):
    raw_lib = json.loads(SCENE_LIB_PATH.read_text(encoding="utf-8"))["scenes"]

    # Unconfigured scenes must explicitly raise ValueError (never silently return v1)
    for unconfigured_cam in (1, 2, 3, 6, 10, 20):
        rec = {"camera": unconfigured_cam, "homography": np.eye(3, dtype=float).tolist()}
        with pytest.raises(ValueError, match="arm_variants.v2"):
            load_topology(
                TOPOLOGY_PATH,
                rec,
                raw_lib[str(unconfigured_cam)]["routes"],
                topology_variant="v2",
            )

    # Unknown camera with explicit v2 must raise KeyError rather than returning None
    with pytest.raises(KeyError):
        load_topology(
            TOPOLOGY_PATH,
            {"camera": 999, "homography": np.eye(3, dtype=float).tolist()},
            [],
            topology_variant="v2",
        )

    # Unsupported variant token must raise ValueError
    with pytest.raises(ValueError, match="Unsupported topology_variant"):
        load_topology(
            TOPOLOGY_PATH,
            {"camera": 4, "homography": np.eye(3, dtype=float).tolist()},
            raw_lib["4"]["routes"],
            topology_variant="v3",
        )

    # resolve_scene_geometry propagates missing v2 error
    dummy_vid = tmp_path / "cam_6.mp4"
    dummy_vid.write_bytes(b"stub")
    with pytest.raises(ValueError, match="arm_variants.v2"):
        moi_eval.resolve_scene_geometry(
            dummy_vid, 1280 / 960, camera=6, topology_variant="v2"
        )

    # Malformed v2 with overlapping arm polygons in a temporary config must raise ValueError
    bad_topo_data = json.loads(TOPOLOGY_PATH.read_text(encoding="utf-8"))
    bad_v2 = dict(bad_topo_data["scenes"]["4"]["arm_variants"]["v2"])
    bad_v2["NW"] = bad_v2["SW"]  # deliberate full overlap
    bad_topo_data["scenes"]["4"]["arm_variants"]["v2"] = bad_v2
    bad_topo_file = tmp_path / "bad_overlap_topo.json"
    bad_topo_file.write_text(json.dumps(bad_topo_data), encoding="utf-8")
    with pytest.raises(ValueError, match="Overlapping arm polygons"):
        load_topology(
            bad_topo_file,
            {"camera": 4, "homography": np.eye(3, dtype=float).tolist()},
            raw_lib["4"]["routes"],
            topology_variant="v2",
        )


@pytest.mark.skipif(
    not CAM4_ROI_PATH.exists(), reason="Requires official ROI: ./download_data.sh aic21"
)
def test_cam4_v2_ne_right_edge_inside_official_roi():
    roi = np.loadtxt(CAM4_ROI_PATH, delimiter=",", dtype=np.int32, encoding="utf-8")
    scene = json.loads(TOPOLOGY_PATH.read_text(encoding="utf-8"))["scenes"]["4"]
    ne = scene["arm_variants"]["v2"]["NE"]
    assert len(ne) == 6
    start, end = np.asarray(ne[2:4]) * (1280, 960)

    # Convexity guarantees the entire segment between the endpoints is inside.
    # The incoming edge from ne[1] may cross the ROI boundary.
    assert cv2.isContourConvex(roi)
    for x, y in (start, (start + end) / 2, end):
        assert cv2.pointPolygonTest(roi, (float(x), float(y)), False) > 0, (x, y)


def test_cam4_v2_zone_transition_membership_and_v1_sw_exit_defect_reproduction():
    raw_lib = json.loads(SCENE_LIB_PATH.read_text(encoding="utf-8"))["scenes"]["4"]
    rec = {"camera": 4, "homography": np.eye(3, dtype=float).tolist()}

    topo_v1 = load_topology(TOPOLOGY_PATH, rec, raw_lib["routes"], topology_variant="v1")
    topo_v2 = load_topology(TOPOLOGY_PATH, rec, raw_lib["routes"], topology_variant="v2")
    obs_points = load_lane_observation_points(TOPOLOGY_PATH, 4)

    points_by_id = {item["id"]: item for item in obs_points}
    assert len(obs_points) == len(points_by_id) == 16
    assert {key: item["arm"] for key, item in points_by_id.items()} == EXPECTED_OBSERVATION_ARMS
    arms_expected = {"NW", "NE", "SE", "SW"}
    assert set(topo_v2["arms"].keys()) == arms_expected
    # Every arm must have both entry and exit independent observation points
    for arm in arms_expected:
        roles = {p["role"] for p in obs_points if p["arm"] == arm}
        assert {"entry", "exit"}.issubset(roles), f"Arm {arm} missing entry/exit point: {roles}"

    # SE arm kept unchanged from v1; NW and SW updated
    np.testing.assert_allclose(topo_v2["arms"]["SE"], topo_v1["arms"]["SE"], atol=1e-7)
    assert not np.array_equal(topo_v2["arms"]["NW"], topo_v1["arms"]["NW"])
    assert not np.array_equal(topo_v2["arms"]["SW"], topo_v1["arms"]["SW"])

    # Validate positive areas, pairwise non-overlap, and actual ZoneTransition.membership() on v2
    report_v2 = validate_topology_observation_points(
        topo_v2, obs_points, width=1280, height=960, fps=15.0, strict=True
    )
    assert report_v2["valid"] is True
    assert report_v2["overlaps"] == []
    assert report_v2["mismatches"] == []
    for arm, area in report_v2["areas"].items():
        assert area > 1e-4, f"Arm {arm} has non-positive area {area}"

    arm_list = sorted(arms_expected)
    for i in range(len(arm_list)):
        for j in range(i + 1, len(arm_list)):
            assert not polygons_overlap(
                topo_v2["arms"][arm_list[i]], topo_v2["arms"][arm_list[j]]
            )

    zt_v2 = ZoneTransition(topo_v2, 1280, 960, 15.0)
    for point_id, expected_arm in EXPECTED_OBSERVATION_ARMS.items():
        pt = tuple(points_by_id[point_id]["point"])
        assert zt_v2.membership(pt) == expected_arm, f"v2 failed on {point_id} at {pt}"

    assert tuple(points_by_id["NE_out_outer"]["point"]) == (0.825, 0.235)
    assert zt_v2.membership((0.825, 0.235)) == "NE"
    assert zt_v2.membership((0.90, 0.21)) is None

    # Verify v1 reproduces the original defect: SW outbound lane points falsely hit NW!
    zt_v1 = ZoneTransition(topo_v1, 1280, 960, 15.0)
    sw_exit_points = [p for p in obs_points if p["arm"] == "SW" and p["role"] == "exit"]
    assert len(sw_exit_points) >= 2
    for item in sw_exit_points:
        pt = tuple(item["point"])
        assert zt_v1.membership(pt) == "NW", (
            f"Expected v1 defect (SW exit hitting NW) on {item}, got {zt_v1.membership(pt)}"
        )
        assert zt_v2.membership(pt) == "SW"

    report_v1 = validate_topology_observation_points(
        topo_v1, obs_points, width=1280, height=960, fps=15.0, strict=False
    )
    assert report_v1["valid"] is False
    with pytest.raises(ValueError, match="membership mismatches"):
        validate_topology_observation_points(
            topo_v1, obs_points, width=1280, height=960, fps=15.0, strict=True
        )


def test_topology_variant_v2_protocol_tag_overwrite_guard_and_no_exp_id_no_csv(
    tmp_path, monkeypatch
):
    _stub_zero_detector(monkeypatch)
    dummy_pt = tmp_path / "stub.pt"
    dummy_pt.write_bytes(b"stub")

    clip = _write_dummy_video(tmp_path / "cam_4.mp4", frames=30, fps=15.0)
    gt_2s = tmp_path / "cam4_2s_gt.csv"
    gt_2s.write_text(
        "video,camera,moi_id,vehicle_class,count,max_frames,duration_sec,frame_window_1based,notes\n"
        "cam_4.mp4,cam_4,5,Car,2,30,2,1..30,synthetic 2s GT\n",
        encoding="utf-8",
    )
    val_csv = tmp_path / "ablation_val.csv"

    expected_v1_tag = (
        "moi_eval(video=cam_4.mp4, frames=1..30, eval_mode=roi_exit, border_exit_policy=verified_border)"
    )
    expected_v2_tag = (
        "moi_eval(video=cam_4.mp4, frames=1..30, eval_mode=roi_exit, "
        "border_exit_policy=verified_border, topology_variant=v2)"
    )

    # 1. Omitting exp_id under v2 must NOT create any ablation CSV
    rep_no_exp = moi_eval.evaluate_moi_ablation(
        clip,
        weights=dummy_pt,
        gt_csv=gt_2s,
        split="val",
        exp_id=None,
        ablation_csv=val_csv,
        device="cpu",
        imgsz=320,
        camera=4,
        topology_variant="v2",
    )
    assert not val_csv.exists()
    assert rep_no_exp["ablation_csv"] is None
    assert rep_no_exp["ablation_row"] is None
    assert rep_no_exp["topology_variant"] == "v2"
    assert expected_v2_tag in rep_no_exp["notes"]

    # Also test CLI main() without --exp-id
    out_json = tmp_path / "diag_v2.json"
    rc = moi_eval.main(
        [
            "--video",
            str(clip),
            "--weights",
            str(dummy_pt),
            "--gt-csv",
            str(gt_2s),
            "--ablation-csv",
            str(val_csv),
            "--device",
            "cpu",
            "--imgsz",
            "320",
            "--camera",
            "4",
            "--topology-variant",
            "v2",
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    assert not val_csv.exists()
    saved_json = json.loads(out_json.read_text(encoding="utf-8"))
    assert expected_v2_tag in saved_json["notes"]

    # 2. Record exp3_geom under default v1, then verify v2 is blocked from overwriting exp3_geom
    rep_v1 = moi_eval.evaluate_moi_ablation(
        clip,
        weights=dummy_pt,
        gt_csv=gt_2s,
        split="val",
        exp_id="exp3_geom",
        notes="baseline geom",
        ablation_csv=val_csv,
        device="cpu",
        imgsz=320,
        camera=4,
    )
    assert val_csv.is_file()
    assert expected_v1_tag in rep_v1["notes"]
    assert "topology_variant=" not in rep_v1["notes"]

    with pytest.raises(ValueError, match="Protocol conflict"):
        moi_eval.evaluate_moi_ablation(
            clip,
            weights=dummy_pt,
            gt_csv=gt_2s,
            split="val",
            exp_id="exp3_geom",
            ablation_csv=val_csv,
            device="cpu",
            imgsz=320,
            camera=4,
            topology_variant="v2",
        )
    assert expected_v1_tag in get_ablation_row("exp3_geom", val_csv)["notes"]
    assert "topology_variant=" not in get_ablation_row("exp3_geom", val_csv)["notes"]

    # 3. Record exp3b_geom under v2, verify idempotence under v2, and verify v1 cannot overwrite exp3b_geom
    rep_v2 = moi_eval.evaluate_moi_ablation(
        clip,
        weights=dummy_pt,
        gt_csv=gt_2s,
        split="val",
        exp_id="exp3b_geom",
        notes="cam4 v2 geom",
        ablation_csv=val_csv,
        device="cpu",
        imgsz=320,
        camera=4,
        topology_variant="v2",
    )
    assert expected_v2_tag in rep_v2["notes"]
    row_v2 = get_ablation_row("exp3b_geom", val_csv)
    assert row_v2 is not None and expected_v2_tag in row_v2["notes"]

    rep_v2_idem = moi_eval.evaluate_moi_ablation(
        clip,
        weights=dummy_pt,
        gt_csv=gt_2s,
        split="val",
        exp_id="exp3b_geom",
        ablation_csv=val_csv,
        device="cpu",
        imgsz=320,
        camera=4,
        topology_variant="v2",
    )
    assert rep_v2_idem["notes"].count("moi_eval(") == 1

    with pytest.raises(ValueError, match="Protocol conflict"):
        moi_eval.evaluate_moi_ablation(
            clip,
            weights=dummy_pt,
            gt_csv=gt_2s,
            split="val",
            exp_id="exp3b_geom",
            ablation_csv=val_csv,
            device="cpu",
            imgsz=320,
            camera=4,
            topology_variant="v1",
        )
