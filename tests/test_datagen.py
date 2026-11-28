"""datagen/{prepare_real,merge}.py: tiny synthetic LeRobot v3 datasets, no network."""

import json
import random

import numpy as np
import pytest

pd = pytest.importorskip("pandas")  # needs the datagen env (lerobot 0.4.4)

from datagen import merge as merge_mod
from datagen import prepare_real as pr
from datagen.mujoco_record import CAMS, features


def make_dataset(root, lengths, task, extra_source, seed=0):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    rng = np.random.default_rng(seed)
    ds = LeRobotDataset.create(repo_id="local/test", fps=20, features=features(), root=str(root),
                               robot_type="ur12e_robotiq_2f140", use_videos=True)
    extra = []
    for e, n in enumerate(lengths):
        for i in range(n):
            a = rng.normal(size=7).astype(np.float32)
            ds.add_frame({
                "observation.state": rng.normal(size=7).astype(np.float32),
                "observation.velocity": rng.normal(size=6).astype(np.float32),
                "action": a, "action.target": a.copy(), "next.done": np.array([i == n - 1]),
                **{f"observation.images.{c}": rng.integers(0, 255, (360, 640, 3), dtype=np.uint8) for c in CAMS},
                "task": f"{task} {e}",
            })
        ds.save_episode()
        extra.append({"episode_index": e, "source": extra_source, "steps": n})
    extra.append({"episode_index": None, "source": extra_source, "success": False})  # failed seed row
    ds.finalize()
    (root / "meta" / "episodes_extra.jsonl").write_text("".join(json.dumps(r) + "\n" for r in extra))
    return root


@pytest.fixture(scope="module")
def two_datasets(tmp_path_factory):
    base = tmp_path_factory.mktemp("ds")
    a = make_dataset(base / "sim", [3, 4], "sim task", "sim", seed=1)
    b = make_dataset(base / "real", [5], "real task", "real", seed=2)
    return a, b


def test_merge_with_weights(two_datasets, tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    a, b = two_datasets
    out = tmp_path / "merged"
    weights = merge_mod.parse_weights(["real=2"], [a, b])
    assert weights == [1, 2]
    r = merge_mod.merge(out, [a, b], weights)
    assert r["episodes"] == 4 and r["frames"] == 3 + 4 + 5 + 5

    info = json.loads((out / "meta" / "info.json").read_text())
    src_info = json.loads((a / "meta" / "info.json").read_text())
    assert info["features"] == src_info["features"]
    assert info["total_episodes"] == 4 and info["total_frames"] == 17 and info["fps"] == 20
    assert info["robot_type"] == "ur12e_robotiq_2f140"

    extra = [json.loads(line) for line in (out / "meta" / "episodes_extra.jsonl").read_text().splitlines()]
    assert [r["episode_index"] for r in extra] == [0, 1, 2, 3]
    assert [r["source"] for r in extra] == ["sim", "sim", "real", "real"]
    assert [r["src_episode_index"] for r in extra] == [0, 1, 0, 0]
    assert [r["repeat"] for r in extra] == [0, 0, 0, 1]
    assert [r["steps"] for r in extra] == [3, 4, 5, 5]

    ds = LeRobotDataset("local/rc-merged", root=out)
    assert len(ds) == 17 and ds.meta.total_episodes == 4
    lengths = ds.meta.episodes["length"]
    assert list(lengths) == [3, 4, 5, 5]
    last = ds[16]
    assert int(last["episode_index"]) == 3 and bool(last["next.done"])
    assert tuple(last["observation.images.wrist"].shape) == (3, 360, 640)
    assert ds[0]["task"] == "sim task 0" and last["task"] == "real task 0"


def test_merge_rejects_feature_mismatch(two_datasets, tmp_path):
    a, _ = two_datasets
    bad = tmp_path / "bad"
    (bad / "meta").mkdir(parents=True)
    info = json.loads((a / "meta" / "info.json").read_text())
    del info["features"]["action.target"]
    (bad / "meta" / "info.json").write_text(json.dumps(info))
    with pytest.raises(SystemExit, match="action.target"):
        merge_mod.check_compatible([a, bad])


def test_gripper_rescale():
    x = np.array([0.0, 0.4, 0.8, 0.84, 1.0, -0.01], dtype=np.float32)
    y = pr.rescale_gripper(x)
    assert y.dtype == np.float32
    np.testing.assert_allclose(y, [0.0, 0.5, 1.0, 1.0, 1.0, 0.0], atol=1e-6)


def test_gripper_decision():
    assert pr.gripper_decision(np.full(100, 0.8))["rescale"]
    assert not pr.gripper_decision(np.full(100, 1.0))["rescale"]
    transient = np.concatenate([np.full(9999, 0.8), [1.0]])  # a few settling frames above 0.85
    d = pr.gripper_decision(transient)
    assert d["max"] == 1.0 and d["frames_above"] == 1 and d["rescale"]


def test_relabel_deterministic_and_from_pool():
    for task in ("bolt_to_tray", "bolt_to_fixture", "nut_to_fixture"):
        a = [pr.relabel(task, "orig", pr.episode_rng(0, e), 0.3) for e in range(50)]
        b = [pr.relabel(task, "orig", pr.episode_rng(0, e), 0.3) for e in range(50)]
        c = [pr.relabel(task, "orig", pr.episode_rng(1, e), 0.3) for e in range(50)]
        assert a == b and a != c
        assert set(a) <= set(pr.POOLS[task]) | {"orig"}
        assert "orig" in a and len(set(a) - {"orig"}) > 1
    assert all(pr.relabel("nut_to_fixture", "orig", pr.episode_rng(0, e), 1.0) == "orig" for e in range(20))
    assert all(pr.relabel("nut_to_fixture", "orig", pr.episode_rng(0, e), 0.0) != "orig" for e in range(20))


def test_relabel_washer_and_pools():
    assert len(pr.POOLS["bolt_to_tray"]) == len(pr.POOLS["washer_to_tray"]) == 8
    assert len(pr.POOLS["bolt_to_fixture"]) == 6 and len(pr.POOLS["nut_to_fixture"]) == 4
    w = {pr.relabel("bolt_to_tray", "o", pr.episode_rng(3, e), 0.0, washer=True) for e in range(40)}
    assert w <= set(pr.POOLS["washer_to_tray"]) and all("washer" in s for s in w)
    assert pr.task_id_from_text("Move the object from the table into the tray.") == "bolt_to_tray"
    assert pr.task_id_from_text("Pick the hex nut and seat it in the matching hex pocket.") == "nut_to_fixture"
    assert pr.task_id_from_text("Pick the bolt and insert it into the matching round hole.") == "bolt_to_fixture"


def episode_rows(n, start=None, ts_gap_at=None, nan_at=None):
    rng = random.Random(0)
    state = [np.array(list(start if start is not None else pr.HOME_Q) + [0.8], dtype=np.float32) for _ in range(n)]
    ts = [i / 20 for i in range(n)]
    if ts_gap_at is not None:
        ts = [t + (0.05 if i >= ts_gap_at else 0) for i, t in enumerate(ts)]
    act = [np.array([rng.random() for _ in range(6)] + [0.0], dtype=np.float32) for _ in range(n)]
    if nan_at is not None:
        act[nan_at][2] = np.nan
    return pd.DataFrame({"observation.state": state, "observation.velocity": [np.zeros(6, np.float32)] * n,
                         "action": act, "timestamp": ts, "frame_index": list(range(n)),
                         "index": list(range(100, 100 + n))})


def test_audit_episode():
    ok = pr.audit_episode(episode_rows(10), {c: 10 for c in CAMS}, 20)
    assert ok["drop_reasons"] == [] and ok["flags"] == [] and ok["start_dist"] < 1e-6

    off = pr.HOME_Q.copy()
    off[1] += 0.3
    a = pr.audit_episode(episode_rows(10, start=off), {c: 10 for c in CAMS}, 20)
    assert a["drop_reasons"] == [] and "off_home" in a["flags"] and abs(a["start_dist"] - 0.3) < 1e-5

    assert any(r.startswith("timestamp_gaps") for r in
               pr.audit_episode(episode_rows(10, ts_gap_at=4), {c: 10 for c in CAMS}, 20)["drop_reasons"])
    assert any(r.startswith("nan") for r in
               pr.audit_episode(episode_rows(10, nan_at=3), {c: 10 for c in CAMS}, 20)["drop_reasons"])
    assert pr.audit_episode(episode_rows(10), {"wrist": 9, "left": 10, "right": 10}, 20)["drop_reasons"] == ["video_wrist 9!=10"]
