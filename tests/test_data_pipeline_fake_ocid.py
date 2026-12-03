"""Run the dataset scripts end to end on a tiny fake OCID tree (format test, not a dataset result)."""

import subprocess
import sys
from pathlib import Path

import pytest

from conftest import write_fake_ocid
from vlg.utils import read_json, read_jsonl

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def fake_env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ocid")
    seqs = {}
    for sub, loc, cat in (("ARID20", "table", ""), ("ARID10", "floor", "box"), ("YCB10", "table", "curved")):
        for s in range(1, 5):
            for view in ("bottom", "top"):
                parts = [sub, loc, view] + ([cat] if cat else []) + [f"seq{s:02d}"]
                seqs["/".join(parts)] = 5
    write_fake_ocid(tmp / "OCID-dataset", seqs, with_pcd=True)
    env = {"OCID_ROOT": str(tmp / "OCID-dataset"), "VLG_WORK": str(tmp / "work"), "PATH": "/usr/bin:/bin"}
    meta = tmp / "meta"
    common = ["--set", f"data.metadata_dir={meta}", "qa.min_answer_area=10", "qa.min_count_area=10",
              "qa.relation_margin_px=5", "qa.extreme_margin_px=3", "qa.closest_margin_px=2",
              "geometry.min_valid_pixels=5", "qa.neighbor_margin_px=2", "qa.neighbor_min_offset_px=3"]

    def run(script, *extra):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *extra, *common],
                           env=env, capture_output=True, text=True, cwd=tmp)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout

    run("prepare_dataset.py", "--intrinsics-frames", "3", "--workers", "2")
    run("generate_qa.py", "--workers", "2", "--examples-per-task", "0")
    return {"tmp": tmp, "meta": meta, "work": tmp / "work" / "ocid"}


def test_splits_and_intrinsics(fake_env):
    splits = read_json(fake_env["meta"] / "ocid_splits.json")
    assert set(splits["assignment"].values()) == {"train", "val", "test"}
    intr = read_json(fake_env["meta"] / "ocid_intrinsics.json")
    assert set(intr) == {"bottom", "top"}
    assert intr["top"]["fx"] == pytest.approx(50.0, abs=1e-3) and intr["top"]["cy"] == pytest.approx(23.5, abs=1e-3)


def test_scenes_have_geometry_and_gt(fake_env):
    rows = read_jsonl(fake_env["work"] / "scenes" / "train.jsonl")
    assert rows and all(len(r["objects"]) == r["meta"]["frame_index"] for r in rows)
    o = rows[-1]["objects"][0]
    assert o["depth"]["status"] == "success" and o["gt_n_points"] == o["mask_area"]
    err = sum((a - b) ** 2 for a, b in zip(o["depth"]["position_camera_m"], o["gt_position_camera_m"])) ** 0.5
    assert err < 1e-3


def test_qa_files_and_no_leakage(fake_env):
    groups = {}
    for sp in ("train", "val", "test"):
        for r in read_jsonl(fake_env["work"] / "qa" / f"{sp}.jsonl"):
            assert groups.setdefault(r["scene_group"], sp) == sp
            assert (fake_env["work"] / r["image_overlay"]).exists()
            assert "Respond with JSON only" in r["prompt"] and r["answer_text"].startswith("{")
    stats = read_json(fake_env["meta"] / "ocid_qa_stats.json")
    assert stats["leakage_check"].startswith("passed")
    assert sum(stats["per_split"]["train"]["per_task"].values()) > 0


def test_geometry_eval_runs(fake_env, tmp_path):
    env = {"OCID_ROOT": str(fake_env["tmp"] / "OCID-dataset"), "VLG_WORK": str(fake_env["tmp"] / "work"),
           "PATH": "/usr/bin:/bin"}
    out = tmp_path / "geo.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_geometry.py"), "--split", "train",
                        "--workers", "2", "--out", str(out)], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rep = read_json(out)
    assert rep["clean:robust"]["n"] > 0 and rep["clean:robust"]["median_mm"] < 1.0
