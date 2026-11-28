"""LOCAL ONLY: the practice engine plus a debug side channel that serves the live true scene.

    GET http://127.0.0.1:8091/state -> {"step": n, "scene": SceneState.to_dict()}

The oracle policy (`policy/expert_policy.py` with RC_ORACLE_URL set) reads it to run the controller on the
true state through the real /act API. Judging has no such channel; perception replaces it.

Run from the kit's engine folder, with the same arguments as `python -m rc_engine`:
    cd ~/Downloads/reality-check-practice/engine
    PYTHONPATH=. MUJOCO_GL=cgl .venv/bin/python "<repo>/tools/oracle_engine.py" [--port 8090] [--tasks ...]
Set ORACLE_PORT to move the side channel off 8091.
"""
from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rc_engine import __main__ as engine_main  # noqa: E402
from rc_engine import episode  # noqa: E402

from policy.scene import scene_from_env  # noqa: E402

MANAGERS: list = []
_init = episode.EpisodeManager.__init__


def _capture(self, *a, **kw):
    _init(self, *a, **kw)
    MANAGERS.append(self)


episode.EpisodeManager.__init__ = _capture


def _live_env():
    for mgr in reversed(MANAGERS):
        env = mgr.env
        while env is not None and not hasattr(env, "_parts"):
            env = getattr(env, "env", None) or getattr(env, "inner", None)
        if env is not None:
            return env
    return None


class _Debug(BaseHTTPRequestHandler):
    def log_message(self, *a) -> None:
        pass

    def do_GET(self) -> None:
        env = _live_env()
        if self.path != "/state" or env is None:
            body, code = {"error": "no live tabletop episode"}, 404
        else:
            body, code = {"step": int(env.step_count), "scene": scene_from_env(env).to_dict()}, 200
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def main() -> None:
    port = int(os.environ.get("ORACLE_PORT", "8091"))
    srv = ThreadingHTTPServer(("127.0.0.1", port), _Debug)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[oracle] true-scene side channel on http://127.0.0.1:{port}/state", flush=True)
    engine_main.main(sys.argv[1:])


if __name__ == "__main__":
    main()
