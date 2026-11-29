"""List the Newton model's collision shapes for the gripper, moving jaw, cup and desk.

    %PY% tools\\shape_probe.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(line_buffering=True)

import argparse  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

ap = argparse.ArgumentParser()
add_launcher_args(ap)
args_cli = ap.parse_args()

import numpy as np  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg  # noqa: E402

from buddy.sim import scene as S  # noqa: E402


def main():
    sim_cfg = sim_utils.SimulationCfg(dt=1 / 120, device=args_cli.device, physics=NewtonCfg(solver_cfg=MJWarpSolverCfg()))
    with launch_simulation(sim_cfg, args_cli):
        sim = sim_utils.SimulationContext(sim_cfg)
        InteractiveScene(S.BuddySceneCfg(num_envs=1, env_spacing=4.0))
        sim.reset()
        pm = getattr(sim, "physics_manager", None)
        print("physics manager:", type(pm))
        model = pm.get_model() if pm is not None else None
        if model is None:
            from isaaclab_newton.physics import NewtonManager

            model = NewtonManager.get_model() if hasattr(NewtonManager, "get_model") else None
        print("model:", type(model))
        attrs = [a for a in dir(model) if a.startswith("shape_")]
        print("shape attrs:", attrs)
        labels = list(model.shape_label)
        body = model.shape_body.numpy()
        flags = model.shape_flags.numpy() if hasattr(model, "shape_flags") else None
        stype = model.shape_type.numpy() if hasattr(model, "shape_type") else None
        group = model.shape_collision_group.numpy() if hasattr(model, "shape_collision_group") else None
        scale = model.shape_scale.numpy() if hasattr(model, "shape_scale") else None
        blabels = list(model.body_label) if hasattr(model, "body_label") else []
        for i, lab in enumerate(labels):
            if any(k in lab for k in ("moving_jaw", "gripper", "Cup", "Desk")):
                bl = blabels[body[i]] if 0 <= body[i] < len(blabels) else body[i]
                print(f"{i:4d} {lab:90s} body={bl} type={stype[i] if stype is not None else '?'} "
                      f"flags={flags[i] if flags is not None else '?'} group={group[i] if group is not None else '?'} "
                      f"scale={np.round(scale[i], 4) if scale is not None else '?'}")
        pairs = model.shape_contact_pairs.numpy()
        print("contact pairs with the cup (63):", [tuple(map(int, pr)) for pr in pairs if 63 in pr])
        print("contact pairs with the desk (3):", [tuple(map(int, pr)) for pr in pairs if 3 in pr])
        print("filter pairs with cup:", [pr for pr in list(model.shape_collision_filter_pairs) if 63 in pr][:20])
        for a in ("shape_collision_filter_pairs", "shape_contact_pairs"):
            if hasattr(model, a):
                v = getattr(model, a)
                print(a, type(v), (len(v) if hasattr(v, "__len__") else ""))
        try:
            from newton import ShapeFlags

            print("ShapeFlags:", {k: int(v) for k, v in ShapeFlags.__members__.items()})
        except Exception as e:  # noqa: BLE001
            print("ShapeFlags n/a", e)


if __name__ == "__main__":
    main()
