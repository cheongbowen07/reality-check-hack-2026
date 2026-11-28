import numpy as np, mujoco
from rc_engine.tasks.tabletop import TabletopEnv
for task in ["bolt_to_tray", "bolt_and_nut_to_fixture"]:
    env = TabletopEnv(task)
    env.render = False if hasattr(env, "render") else None
    obs = env.reset(0)
    d = env.data
    print("==", task, "goals", [(g.part, g.seat, g.pose) for g in env.task.goals])
    print("tip", d.site_xpos[env.tip].round(3), "tip z-axis", d.site_xmat[env.tip].reshape(3,3)[:,2].round(2))
    for tp in env.task.parts:
        p, R = env.part_pose(tp.name); print("part", tp.name, tp.part.shape, p.round(3), "x-axis", R[:,0].round(2))
    for g in env.task.goals:
        sp, sq = env.seated_pose(g); print("seat", g.part, g.seat, sp.round(3))
    print("grip q", env.grip_open_q, env.grip_closed_q, "nq", env.model.nq, "joints", [env.model.joint(i).name for i in range(8)])
