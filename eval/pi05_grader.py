"""Run the bundle's judged episode loop with local engine and policy adapters."""

import json
import threading
import time
from collections import Counter
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from rc_engine.arm_limits import TCP_FORCE_LIMIT
from rc_engine.episode import EngineError, EpisodeManager
from rc_engine.score import SCORER
from rc_engine.tasks import variation
from rc_engine.tasks.tabletop import TabletopEnv
from rc_runner.episode import ACT_BUDGET_EXCEEDED, PROTECTIVE_STOP, EpisodeSettings, build_envelope, run_episode
from rc_runner.errors import ActionRejected, EngineInfraError
from rc_runner.motion import MotionViolation, clamp_action
from rc_runner.policy_client import ActResult, DEFAULT_MAX_RESPONSE_BYTES, PolicyFailure
from rc_sdk.contract import observation_error

from datagen.mujoco_record import record, use_profile
from expert.planner.kinematics import Arm
from expert.planner.motion import Tracker
from expert.planner.rc_scene import RcScene
from expert.planner.skills import goal_script
from expert.planner.variants import task

END_REASONS = ("success", "steps", "act_budget", PROTECTIVE_STOP)


class LocalEngine:
    def __init__(self, task_id, *, wide=False):
        self.env = TabletopEnv(task(task_id))
        self.manager = EpisodeManager({task_id: self.env}, jpeg_quality=90)
        if wide:
            use_profile(self.env, "wide")

    def reset(self, task_id, seed, **options):
        return self.manager.reset({"task_id": task_id, "seed": seed, **options})

    def step(self, episode_id, step, action):
        try:
            return self.manager.step({"episode_id": episode_id, "step": step, "action": action})
        except EngineError as exc:
            if exc.code == "policy_protocol_violation":
                raise ActionRejected(str(exc)) from exc
            raise EngineInfraError(str(exc)) from exc


class LocalPolicy:
    def __init__(self, policy):
        self.policy = policy
        self.lock = threading.Lock()
        self.latencies = []

    def act(self, body, *, episode_id, step, request_finished=None, **_):
        observation = json.loads(body)
        error = observation_error(observation)
        if error:
            raise EngineInfraError(error)
        with self.lock:
            start = time.monotonic()
            try:
                action = self.policy.act(observation)
            finally:
                elapsed = time.monotonic() - start
                self.latencies.append(elapsed * 1000)
                if request_finished is not None:
                    request_finished(elapsed)
        response = json.dumps({"episode_id": episode_id, "step": step, "action": action})
        if len(response.encode()) > DEFAULT_MAX_RESPONSE_BYTES:
            raise PolicyFailure("policy_error", "/act response exceeded 2 MiB")
        return ActResult(action, 1, elapsed * 1000, request_seconds=elapsed)


class ExpertPolicy:
    def __init__(self, env):
        self.env = env

    def act(self, obs):
        if obs["step"] == 0:
            self.tracker = Tracker(Arm(self.env.model), obs["proprio"]["joint_pos"], gripper=1.0)
            self.script = goal_script(RcScene(self.env), self.tracker, list(self.env.task.goals))
        else:
            self.tracker.observe(obs["proprio"]["joint_pos"], self.env.target)
        cmd = next(self.script)
        return {"type": "joint_delta", "values": cmd.delta.tolist(), "gripper": float(cmd.gripper)}


def warmup(engine, policy, task_id):
    setup = engine.reset(task_id, 0, options={"profile": "public"})
    obs = setup["observation"]
    warmup_id = f"warmup-{setup['episode_id']}"
    body = build_envelope(obs, warmup_id, 0)
    for _ in range(3):
        result = policy.act(body, episode_id=warmup_id, step=0)
        try:
            clamp_action(result.action, setup["simulator_state"]["target"])
        except MotionViolation:
            pass


def repetition(engine, policy, task_id, seed, ordinal, profile, room=""):
    spec = engine.env.spec
    info = {"task_id": task_id, "wire_id": spec.policy_task_id(), "control_hz": spec.control_hz,
            "episode_length": spec.episode_length}
    start = time.monotonic()
    policy.latencies.clear()
    options = {"profile": "eval" if profile == "eval" else "public"}
    if room:
        options["room"] = room
    result = run_episode(
        engine=engine, policy=policy, task=info, label=task_id, seed=seed, ordinal=ordinal,
        settings=EpisodeSettings(judged=True),
        episode_options=options,
    )
    with policy.lock:
        latencies = list(policy.latencies)
    stop = ((engine.manager.last_payload or {}).get("info") or {}).get(PROTECTIVE_STOP)
    if stop is not None:
        reason = PROTECTIVE_STOP
    elif result.success:
        reason = "success"
    elif result.end_reason == ACT_BUDGET_EXCEEDED:
        reason = "act_budget"
    else:
        reason = result.failure_code or "steps"
    tcp_peak = result.safety_peaks.get("tcp_force_n")
    return {
        "seed": seed, "profile": profile, "score": result.score or 0.0, "success": result.success,
        "steps": result.steps, "act_calls": len(latencies), "act_seconds": sum(latencies) / 1000,
        "end_reason": reason, "protective_stop": stop,
        "tcp_force_peak_n": tcp_peak, "tcp_force_notice": tcp_peak is not None and tcp_peak > TCP_FORCE_LIMIT,
        "failure_code": result.failure_code, "wall_seconds": time.monotonic() - start,
    }


def grade(task_id, seeds, policy_factory, pack=None, room=""):
    if pack and not room:
        variation.load_eval_profile(pack)
    has_eval = not room and variation.eval_profile() is not None
    engine = LocalEngine(task_id, wide=not has_eval and not room)
    before_load = time.monotonic()
    policy = LocalPolicy(policy_factory())
    model_load_seconds = time.monotonic() - before_load
    warmup(engine, policy, task_id)
    rows = []
    for i, seed in enumerate(seeds):
        profile = ("public" if not has_eval or i else "eval") if room or has_eval else "wide"
        row = repetition(engine, policy, task_id, seed, i + 1, profile, room)
        print(json.dumps({"task": task_id, **row}), flush=True)
        rows.append(row)
    return {"task": task_id, "episodes": rows, "model_load_seconds": model_load_seconds, **summarize(rows)}


def summarize(rows):
    calls = sum(r["act_calls"] for r in rows)
    reasons = Counter(row["end_reason"] for row in rows)
    stop_limits = Counter(row["protective_stop"]["limit"] for row in rows
                          if row["end_reason"] == PROTECTIVE_STOP)
    return {
        "mean_score": mean(r["score"] for r in rows),
        "success_rate": mean(r["success"] for r in rows),
        "mean_act_ms": 1000 * sum(r["act_seconds"] for r in rows) / calls if calls else None,
        "end_reason_counts": {**dict.fromkeys(END_REASONS, 0), **reasons},
        "protective_stop_by_limit": dict(stop_limits),
        "tcp_force_notice_count": sum(r["tcp_force_notice"] for r in rows),
    }


def validate_expert(task_id, compare_recorder=False):
    engine = LocalEngine(task_id)
    policy = LocalPolicy(ExpertPolicy(engine.env))
    rows = []
    for seed in range(4):
        row = repetition(engine, policy, task_id, seed, seed + 1, "public")
        print(json.dumps({"task": task_id, **row}), flush=True)
        rows.append(row)
    recorder_rollout = None
    if compare_recorder:
        with TemporaryDirectory() as temp:
            output = Path(temp) / "recorder"
            record(task_id, [0], output, profile="public", action="target")
            recorder_rollout = json.loads((output / "meta" / "episodes_extra.jsonl").read_text())
        row = rows[0]
        if (recorder_rollout["error"] or row["failure_code"] or row["success"] != recorder_rollout["success"]
                or row["steps"] != recorder_rollout["steps"] or round(row["score"], 2) != recorder_rollout["score"]):
            raise RuntimeError(f"{task_id} seed 0: expert validation did not match the recorder")
    successes = [row for row in rows if row["success"]]
    if not successes or any(row["score"] < 70 for row in successes):
        raise RuntimeError(f"{task_id}: expected expert successes scoring 70 or higher")
    return {"task": task_id, "scorer": SCORER, "grader": rows, "recorder_rollout": recorder_rollout}
