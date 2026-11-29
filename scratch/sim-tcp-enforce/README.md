# Simulation-only transit speed: partial enforce sweep

Policy base: `8d36ed2b525f3bc329e5f391c0ff7d6ba5a1858d` plus local simulation-only instrumentation and opt-in speed changes. All four arms within each task/seed share a container. These rows were collected on A100-80GB with protective stops enforced. The base uses 0.445 m/s transit and a 0.45 m/s safety cap; the experimental caps are X+0.005 m/s.

The H2 proxy uses `tasks/x_bolt_standing_tray.json` from detector revision `6e114454a41196dcc252e188889612e6924e5dda`, with public visibility changed to hidden and wire ID 2 assigned by the harness. The official hidden metadata is unverified.

The per-substep column samples the engine's instantaneous tool0 speed used for protective stops. The end-of-control column samples it at each 50 ms control-step boundary. The 50 ms mean column is computed from the ten substep samples; it is not the speed criterion in the engine. Negative step deltas mean fewer steps than base. Standard error is computed on paired score differences.

The requested task/seed matrix is incomplete. Every tested increase has already produced a WOB quality loss relative to base, so this snapshot does not qualify any value as a default.
