# Copyright (c) 2026 team botanical-mews. All rights reserved. Not for reuse by other teams. Fingerprint bm-bc9463f4bfe6.
"""Closed-loop test of policy/scripted_policy.py in the simulator with an ORACLE scene estimator
(ground-truth poses from the engine), i.e. the planner-in-policy path with perfect perception.

    PYTHONPATH=pack/reality-check-practice/engine:.:rc_sdk RC_WEIGHTS_DIR=weights_out \
        ~/.venvs/rc-engine/bin/python -m datagen.test_scripted_policy --tasks bolt_to_tray --seeds 0-9

Needs weights_out/planner/ (scripts/export_planner_assets.py). Headless (the oracle ignores images).
`--noise MM` adds Gaussian position noise (and DEG yaw noise) to the oracle to see how much
perception error the planner tolerates.
"""
from __future__ import annotations

import argparse
import collections
import math
import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


class Oracle:
    def __init__(self, env, noise_mm: float = 0.0, noise_deg: float = 0.0, seed: int = 0) -> None:
        self.env = env
        self.noise = noise_mm / 1000.0
        self.noise_yaw = math.radians(noise_deg)
        self.rng = np.random.default_rng(seed)

    def _jitter(self, pos, R):
        pos = np.array(pos, float)
        if self.noise:
            pos[:2] += self.rng.normal(0, self.noise, 2)
        if self.noise_yaw:
            a = self.rng.normal(0, self.noise_yaw)
            c, s = math.cos(a), math.sin(a)
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R
        return pos, R

    def estimate(self, images, proprio, obs):
        env = self.env
        fp = env.fixture_pose
        fx, fy = fp.x, fp.y
        fyaw = fp.yaw
        if self.noise:
            fx, fy = fx + self.rng.normal(0, self.noise), fy + self.rng.normal(0, self.noise)
        if self.noise_yaw:
            fyaw += self.rng.normal(0, self.noise_yaw)
        parts = []
        for name in [tp.name for tp in env.task.parts] + list(env.active_clutter):
            pos, R = self._jitter(*env.part_pose(name))
            parts.append(SimpleNamespace(name=name, part_id=env._parts[name].part.part_id, position=pos, rotation=R))
        return SimpleNamespace(fixture=(fx, fy, fyaw), parts=parts)

    def refine_part(self, images, proprio, part_id, prior_position, prior_rotation=None, max_dist=0.04):
        env = self.env
        names = [n for n in [tp.name for tp in env.task.parts] + list(env.active_clutter)
                 if env._parts[n].part.part_id == part_id]
        best = min(names, key=lambda n: np.linalg.norm(env.part_pose(n)[0][:2] - np.asarray(prior_position)[:2]),
                   default=None)
        if best is None or np.linalg.norm(env.part_pose(best)[0][:2] - np.asarray(prior_position)[:2]) > max_dist:
            return None
        return self._jitter(*env.part_pose(best))

    def estimate_part(self, images, proprio, part_id, prior):
        env = self.env
        names = [n for n in [tp.name for tp in env.task.parts] + list(env.active_clutter)
                 if env._parts[n].part.part_id == part_id]
        if not names:
            return None
        name = min(names, key=lambda n: np.linalg.norm(env.part_pose(n)[0][:2] - np.asarray(prior)[:2]))
        return self._jitter(*env.part_pose(name))


PROFILE = {"profile": "public"}


def test_duplicate_bolt_class_in_ordered_holes():
    # botanical-mews fingerprint bm-5c7ed97374b0 (all rights reserved; see LICENSE)
    from policy.scripted_policy import RCScriptedPolicy

    parts = [
        SimpleNamespace(name=name, part_id=pid, class_probs=probs,
                        position=np.zeros(3), rotation=np.eye(3))
        for name, pid, probs in (
            ("long", "bolt_m30x100", {}),
            ("short", "bolt_m16x50", {"bolt_m16x50": 0.90, "bolt_m24x70": 0.06}),
            ("middle", "bolt_m16x50", {"bolt_m16x50": 0.55, "bolt_m24x70": 0.38}),
        )
    ]
    policy = RCScriptedPolicy()
    policy.estimator = SimpleNamespace(estimate=lambda *args: SimpleNamespace(parts=parts, fixture=(0, 0, 0)))
    policy.world = SimpleNamespace(
        set_fixture=lambda *args: None,
        set_parts=lambda values: setattr(policy.world, "parts", dict((p[0], p[1]) for p in values)),
        seats={"tray": SimpleNamespace(xy=(0, 0))},
        task=SimpleNamespace(),
    )
    for instruction in (
        "Populate the bolt holes from largest to smallest: each bolt goes in the bore made for it.",
        "Start with the longest bolt, follow with the middle one, and finish with the shortest; use their matching holes.",
    ):
        policy._plan_scene({"instruction": instruction, "proprio": {}, "episode_id": "test", "step": 0})
        assert [(g.part, g.seat) for g in policy.goals] == [
            ("long", "bore_m30"), ("middle", "bore_m24"), ("short", "bore_m16"),
        ]
        assert policy.world.parts["middle"] == "bolt_m24x70"
        assert parts[2].part_id == "bolt_m16x50"

    policy._plan_scene({"instruction": "Put all three bolts in the tray.", "proprio": {},
                        "episode_id": "test", "step": 0})
    assert policy.world.parts["middle"] == "bolt_m16x50"


def test_bolt_first_only_for_independent_public_fixture_goals():
    from policy.planner.instructions import Goal
    from policy.scripted_policy import _public_fixture_bolt_first

    bolt = Goal("bolt", "bore_m16")
    nut = Goal("nut", "hex_m30")
    public = "bolt_and_nut_to_fixture"
    assert _public_fixture_bolt_first(public, [nut, bolt]) == [bolt, nut]
    assert _public_fixture_bolt_first(public, [bolt, nut]) == [bolt, nut]
    for hidden in ("1", "2", "3", "4", "unknown", None):
        assert _public_fixture_bolt_first(hidden, [nut, bolt]) == [nut, bolt]
    dependent = Goal("nut", "hex_m30", on="bolt")
    assert _public_fixture_bolt_first(public, [dependent, bolt]) == [dependent, bolt]


def test_m24_safe_fallback_press_gates():
    from unittest.mock import patch
    from datagen.expert import TASK_SCOPE, _m24_head_press

    bolt = SimpleNamespace(part_id="bolt_m24x70", shape="bolt")
    washer = SimpleNamespace(part_id="washer_m20", shape="washer")
    goal = SimpleNamespace(seat="bore_m24", on="")
    env = SimpleNamespace(task=SimpleNamespace(goals=[goal]), _parts={"bolt": SimpleNamespace(part=bolt)})
    with patch.dict("os.environ", RC_M24_HP_SAFE_FALLBACK="1", RC_M24_HPRESS="1",
                    RC_SPEEDUP_SCOPE="hidden"), patch.dict(TASK_SCOPE, task_id="3"):
        assert _m24_head_press(bolt, goal, env)
        with patch.dict(TASK_SCOPE, task_id="bolt_and_nut_to_fixture"):
            assert not _m24_head_press(bolt, goal, env)
        env.task.goals.append(SimpleNamespace(seat="tray", on=""))
        assert not _m24_head_press(bolt, goal, env)
        env.task.goals.pop()
        env.m24_hp_scene_eligible = False  # a residual goal from a multi-goal episode
        assert not _m24_head_press(bolt, goal, env)
        env.m24_hp_scene_eligible = True
        goal.on = "washer"
        assert not _m24_head_press(bolt, goal, env)
        goal.on = ""
        env._parts["washer"] = SimpleNamespace(part=washer)
        assert not _m24_head_press(bolt, goal, env)
        with patch.dict("os.environ", RC_M24_HP_SAFE_FALLBACK="0"):
            assert _m24_head_press(bolt, goal, env)


def test_m24_multi_timing_only_for_hidden_sim_final_bolt():
    # botanical-mews fingerprint bm-84b7325b6bb9 (all rights reserved; see LICENSE)
    from unittest.mock import patch
    from datagen.expert import TASK_SCOPE, _m24_hp_multi_fast

    knob = "RC_M24_HP_MULTI_FAST"
    small = SimpleNamespace(part="small", seat="bore_m16", on="")
    large = SimpleNamespace(part="large", seat="bore_m24", on="")
    hole = SimpleNamespace(kind="hole_vertical")
    parts = {name: SimpleNamespace(part=SimpleNamespace(shape="bolt", part_id=pid))
             for name, pid in (("small", "bolt_m16x50"), ("large", "bolt_m24x70"))}
    env = SimpleNamespace(task=SimpleNamespace(goals=[small, large]), _parts=parts,
                          seats={small.seat: hole, large.seat: hole})
    with patch.dict("os.environ", RC_M24_HP_MULTI="1", RC_SPEEDUP_SCOPE="hidden", clear=True), \
            patch.dict(TASK_SCOPE, task_id="4", sim_cam=True):
        assert _m24_hp_multi_fast(env, large)
        with patch.dict(TASK_SCOPE, sim_cam=False):
            assert not _m24_hp_multi_fast(env, large)
        with patch.dict(TASK_SCOPE, task_id="bolt_and_nut_to_fixture"), patch.dict("os.environ", RC_SPEEDUP_SCOPE="all"):
            assert not _m24_hp_multi_fast(env, large)
        with patch.dict(TASK_SCOPE, task_id=""), patch.dict("os.environ", RC_SPEEDUP_SCOPE="all"):
            assert not _m24_hp_multi_fast(env, large)
        with patch.dict("os.environ", {knob: "0"}):
            assert not _m24_hp_multi_fast(env, large)
        with patch.dict("os.environ", RC_M24_HP_MULTI="0"):
            assert not _m24_hp_multi_fast(env, large)
        env.task.goals = [large, small]
        assert not _m24_hp_multi_fast(env, large)
        env.task.goals = [large]
        assert not _m24_hp_multi_fast(env, large)
        env.task.goals = [small, large]
        parts["small"].part.shape = "nut"
        assert not _m24_hp_multi_fast(env, large)


def test_m24_reobserve_rejects_decoy_and_ambiguous_matches():
    from policy.scripted_policy import RCScriptedPolicy

    def part(part_id, x):
        return SimpleNamespace(part_id=part_id, position=np.array([x, 0.0, 0.0]), rotation=np.eye(3))

    pol = RCScriptedPolicy()
    pol._last_obs = {"proprio": {}}
    scene = SimpleNamespace(parts=[])
    pol.estimator = SimpleNamespace(estimate=lambda *_: scene)
    bolt, decoy = part("bolt_m24x70", 0.0), part("bolt_m30x100", 0.08)
    poses = {"bolt": (bolt.position, bolt.rotation), "decoy": (decoy.position, decoy.rotation)}
    shapes = {n: SimpleNamespace(part=SimpleNamespace(shape="bolt")) for n in poses}
    changes = []
    pol.world = SimpleNamespace(_parts=shapes, part_pose=poses.__getitem__, set_pose=lambda *args: changes.append(args))
    target = part("bolt_m24x70", 0.025)
    for candidates in ([decoy], [target, part("bolt_m24x70", 0.045)], [part("bolt_m24x70", 0.078)]):
        scene.parts = candidates
        assert not pol._reobserve_m24("bolt")
        assert not changes
    scene.parts = [target, decoy]
    assert pol._reobserve_m24("bolt")
    assert changes[0][0] == "bolt"
    np.testing.assert_array_equal(changes[0][1], target.position)


def test_m24_head_clearance_checks_closing_pad_footprint():
    from datagen.expert import Expert

    bolt = SimpleNamespace(shape="bolt", diameter=0.024)
    larger = SimpleNamespace(shape="bolt", diameter=0.030, across_flats=0.046,
                             tip_x=-0.059, under_head_x=0.041, head_height=0.019)
    ex = Expert.__new__(Expert)
    poses = {"other": (np.array([0.010, 0.040, 0.0]), np.eye(3))}
    ex.env = SimpleNamespace(_parts={"bolt": SimpleNamespace(part=bolt), "other": SimpleNamespace(part=larger)},
                             part_pose=poses.__getitem__)
    assert not ex._m24_head_clear("bolt", np.eye(3), np.zeros(3), 0.041)
    poses["other"][0][1] = 0.050
    assert ex._m24_head_clear("bolt", np.eye(3), np.zeros(3), 0.041)
    poses["other"][0][1] = 0.040
    poses["other"][0][0] = 0.100
    assert ex._m24_head_clear("bolt", np.eye(3), np.zeros(3), 0.041)


def test_m24_press_does_not_reparse_a_failed_target():
    from policy.scripted_policy import RCScriptedPolicy

    pol = RCScriptedPolicy()
    pol._episode, pol._phase, pol._done, pol.chunk = "m24", "plan", False, 16
    pol.world = SimpleNamespace(update=lambda _: None)
    pol.expert = SimpleNamespace(act=lambda **_: None, reason="lost target", failed=True,
                                 m24_hp_target_locked=True, grip=1.0)
    action = pol.act({"episode_id": "m24", "proprio": {}})
    assert pol._done
    assert action == {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}


def test_btw_inhand_z_hidden_m30_head_grip_only():
    # botanical-mews fingerprint bm-b9ae9ce86461 (all rights reserved; see LICENSE)
    from datagen.expert import TASK_SCOPE, _btw_inhand_z_shift

    bolt = SimpleNamespace(part_id="bolt_m30x100")
    washer = SimpleNamespace(shape="washer")
    held = ("bolt", np.eye(3), np.array([0.03, 0.00068, -0.005]))
    world = SimpleNamespace(held=held)
    with patch.dict(TASK_SCOPE, task_id="hidden"), patch.dict(os.environ, RC_SPEEDUP_SCOPE="hidden"):
        with patch.dict(os.environ, RC_BTW_INHAND_Z_MM="off"):
            _btw_inhand_z_shift(world, "bolt", bolt, washer)
            assert world.held is held
        with patch.dict(os.environ, RC_BTW_INHAND_Z_MM="2.3"):
            for name, part, support in (
                ("other", bolt, washer),
                ("bolt", SimpleNamespace(part_id="bolt_m24x70"), washer),
                ("bolt", bolt, SimpleNamespace(shape="nut")),
            ):
                _btw_inhand_z_shift(world, name, part, support)
                assert world.held is held
            with patch.dict(TASK_SCOPE, task_id="bolt_and_nut_to_fixture"):
                with patch.dict(os.environ, RC_SPEEDUP_SCOPE="all"):
                    _btw_inhand_z_shift(world, "bolt", bolt, washer)
                    assert world.held is held
            _btw_inhand_z_shift(world, "bolt", bolt, washer)
            assert world.held[0] == held[0] and world.held[1] is held[1]
            np.testing.assert_allclose(world.held[2], [0.03, 0.00068, -0.0027])
            oracle = SimpleNamespace()
            _btw_inhand_z_shift(oracle, "bolt", bolt, washer)
            assert not hasattr(oracle, "held")


def test_tray_look_only_shortens_hidden_sim_tray_hold():
    from datagen.expert import TASK_SCOPE, _place_look_hold

    with patch.dict(os.environ, {"RC_SPEEDUP_SCOPE": "hidden"}):
        os.environ.pop("RC_SIM_HIDDEN", None)
        with patch.dict(TASK_SCOPE, task_id="2", sim_cam=True):
            assert _place_look_hold(True) == 0
            assert _place_look_hold(False) == 3
            with patch.dict(os.environ, RC_SIM_HIDDEN="traycarry,steplim,traystep"):
                assert _place_look_hold(True) == 3
            for mode in (False, None):
                with patch.dict(TASK_SCOPE, sim_cam=mode):
                    assert _place_look_hold(True) == 3
        with patch.dict(TASK_SCOPE, task_id="bolt_to_tray", sim_cam=True):
            with patch.dict(os.environ, RC_SPEEDUP_SCOPE="all"):
                assert _place_look_hold(True) == 3
        with patch.dict(TASK_SCOPE, task_id="bolt_and_nut_to_fixture", sim_cam=True):
            with patch.dict(os.environ, RC_SIM_PUBLIC="fix", RC_FIX_LOOK_HOLD="2"):
                assert _place_look_hold(False) == 2


def test_fixture_nut_shift_respects_sim_gate_and_placement_heading():
    # botanical-mews fingerprint bm-c4e9209c8015 (all rights reserved; see LICENSE)
    from datagen.expert import Expert, TASK_SCOPE

    part = SimpleNamespace(part_id="nut_m30", across_flats=0.046, thickness=0.024)
    seat = SimpleNamespace(seat_id="hex_m30", floor_z=0.04, xy=(0.7, 0.0))
    ex = Expert.__new__(Expert)
    ex.env = SimpleNamespace(data=SimpleNamespace(site_xpos=[np.zeros(3)], site_xmat=[np.eye(3)]),
                             tip=0, task=SimpleNamespace(goals=[]))
    ex.part = lambda _: part
    ex.pose = lambda _: (np.zeros(3), np.eye(3))
    ex.tcp = lambda: ex.pose("nut")
    ex._nut_pocket_grasp = lambda *_: (np.eye(3), 0.01)
    ex._pick = ex._move = ex._set_grip = ex._settle = lambda *_, **__: ()
    ex._wrist_ok = lambda *_: (True, 1.0)
    ex.vary = ex.fast = ex._tray_goal = False
    hover = []
    ex._transit = lambda p, _: hover.append(p) or ()

    with patch.dict(os.environ, RC_SIM_PUBLIC="nut,fix", RC_NUT_INHAND_Y_MM="0"):
        for task_id, sim, p_id, knob, yaw_sign, expected_shift in (
            ("bolt_and_nut_to_fixture", True, "nut_m30", "0.5", 1, 0.0005),
            ("bolt_and_nut_to_fixture", True, "nut_m30", "0.5", -1, 0),
            ("bolt_and_nut_to_fixture", True, "nut_m30", "off", 1, 0),
            ("bolt_and_nut_to_fixture", False, "nut_m30", "0.5", 1, 0),
            ("bolt_and_nut_to_fixture", True, "nut_m24", "0.5", 1, 0),
            ("bolt_to_tray", True, "nut_m30", "0.5", 1, 0),
        ):
            part.part_id = p_id
            yaw = yaw_sign * math.pi / 4 * 0.5
            ex.env.seated_pose = lambda _: (None, [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
            with patch.dict(TASK_SCOPE, task_id=task_id, sim_cam=sim), patch.dict(os.environ, RC_FIX_NUT_INHAND_X_MM=knob):
                list(ex._nut_to_pocket("nut", seat))
            np.testing.assert_allclose(hover.pop(),
                                       np.array([0.6995, 0, 0.105]) -
                                       expected_shift * np.array([math.cos(yaw), math.sin(yaw), 0]))


def test_fixture_step_defaults_are_scoped_to_public_sim():
    from datagen.expert import TASK_SCOPE, _fix_has, topple_fast

    with patch.dict(os.environ, RC_SPEEDUP_SCOPE="hidden", RC_SIM_PUBLIC="fix"):
        for knob in ("RC_FIX_PRESS", "RC_FIX_TPICK", "RC_FIX_TOPPLE_FAST", "RC_TOPPLE_FAST"):
            os.environ.pop(knob, None)
        for task, sim, enabled in (
            ("bolt_and_nut_to_fixture", True, True),
            ("bolt_and_nut_to_fixture", False, False),
            ("bolt_to_tray", True, False),
            ("sim_two_bolts_to_holes", True, False),
        ):
            with patch.dict(TASK_SCOPE, task_id=task, sim_cam=sim):
                assert _fix_has("RC_FIX_PRESS", "retime") is enabled
                assert _fix_has("RC_FIX_PRESS", "noup") is enabled
                assert _fix_has("RC_FIX_TPICK", "nosettle") is enabled
                assert topple_fast("quick16") is enabled
                assert not _fix_has("RC_FIX_TPICK", "nohold")
        with patch.dict(TASK_SCOPE, task_id="bolt_and_nut_to_fixture", sim_cam=True):
            with patch.dict(os.environ, RC_FIX_TPICK="nosettle, nohold"):
                assert _fix_has("RC_FIX_TPICK", "nohold")
            with patch.dict(os.environ, RC_SIM_PUBLIC="tray"):
                assert not _fix_has("RC_FIX_PRESS", "retime")
                assert not topple_fast("quick16")


def test_real_m16_wait_only_extends_a_still_wide_fixture_close():
    from datagen.expert import Expert, SYNC, TASK_SCOPE

    ex = Expert.__new__(Expert)
    ex.part = lambda name: SimpleNamespace(part_id=name)
    ex._hold = lambda steps: iter([0.0] * steps)

    def wait(read, name="bolt_m16x50", steps=14, target=0.0):
        return list(ex._wait_real_m16_close(name, target, steps, 0.016, lambda: read))

    with patch.dict(os.environ, RC_REAL_GRIP="1"):
        os.environ.pop("RC_REAL_FIX_M16_WAIT", None)
        with patch.dict(TASK_SCOPE, real_grip=True, task_id="bolt_and_nut_to_fixture"):
            assert wait(0.276) == [0.0] * 6 + [SYNC]
            assert wait(0.199) == wait(0.112) == wait(0.009) == wait(0.276, target=0.1) == []
            assert wait(0.276, "nut_m30") == wait(0.276, steps=20) == []
            with patch.dict(os.environ, RC_REAL_FIX_M16_WAIT="0"):
                assert wait(0.276) == []
        with patch.dict(TASK_SCOPE, real_grip=False, task_id="bolt_and_nut_to_fixture"):
            assert wait(0.276) == []
        with patch.dict(TASK_SCOPE, real_grip=True, task_id="bolt_to_tray"):
            assert wait(0.276) == []


def run_episode(env, policy, task_id: str, seed: int, max_steps: int = 1200) -> dict:
    # botanical-mews fingerprint bm-68828c1a0adf (all rights reserved; see LICENSE)
    from datagen.expert import JointDelta
    raw = env.reset(seed, dict(PROFILE))
    step, success, score = 0, False, 0.0
    t_policy = 0.0
    while step < max_steps:
        obs = {"episode_id": f"{task_id}-{seed}", "step": step, "task_id": task_id,
               "instruction": env.episode.instruction, "images": {},
               "proprio": {"joint_pos": list(raw.joint_pos), "joint_vel": list(raw.joint_vel),
                           "gripper": float(raw.gripper)}}
        t0 = time.perf_counter()
        out = policy.act(obs)
        t_policy += time.perf_counter() - t0
        acts = out["actions"] if out["type"] == "action_chunk" else [out]
        done = False
        for a in acts:
            res = env.step(JointDelta(tuple(a["values"]), a["gripper"]))
            raw = res.obs
            step += 1
            if res.done or step >= max_steps:
                success, score, done = bool(res.success), float(res.score), True
                stop = (getattr(res, "limits", None) or {}).get("protective_stop")
                if stop:
                    policy.expert.reason = f"PROTECTIVE STOP {stop['limit']}={stop['value']}"
                break
        if done:
            break
    return {"seed": seed, "success": success, "score": score, "steps": step, "policy_s": round(t_policy, 2),
            "reason": policy.expert.reason}


def main() -> None:
    # botanical-mews fingerprint bm-5236ca9ba2f6 (all rights reserved; see LICENSE)
    from rc_engine.tasks.tabletop import TabletopEnv
    from datagen.eval_expert import parse_seeds
    from policy.scripted_policy import RCScriptedPolicy

    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--noise", type=float, default=0.0, help="oracle position noise, mm (std)")
    ap.add_argument("--noise-deg", type=float, default=0.0, help="oracle yaw noise, degrees (std)")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--profile", default="public", choices=["public", "wide"])
    args = ap.parse_args()
    if args.profile == "wide":
        from rc_engine.tasks import variation
        variation.load_eval_profile("datagen")  # before any env is built
        PROFILE.clear()
        PROFILE["profile"] = "eval"
    catalog = {}
    try:
        from datagen.tasks import task_catalog
        catalog = task_catalog()
    except Exception:
        pass
    for task_id in args.tasks.split(","):
        env = TabletopEnv(catalog.get(task_id, task_id))
        env.render = False
        pol = RCScriptedPolicy()
        pol.estimator = Oracle(env, args.noise, args.noise_deg)
        pol.load()
        res = [run_episode(env, pol, task_id, s) for s in parse_seeds(args.seeds)]
        ok = [r for r in res if r["success"]]
        print(f"{task_id}: {len(ok)}/{len(res)} success, mean score {np.mean([r['score'] for r in res]):.1f}, "
              f"mean steps {np.mean([r['steps'] for r in ok]) if ok else 0:.0f}, "
              f"policy time/ep {np.mean([r['policy_s'] for r in res]):.2f}s", flush=True)
        for reason, n in collections.Counter(r["reason"] for r in res if not r["success"]).most_common():
            print(f"    {n} x {reason or 'no success'}")
        if args.verbose:
            for r in res:
                print("   ", r)
        env.close()


if __name__ == "__main__":
    main()
