#!/usr/bin/env python3
import os, time
from pathlib import Path
import numpy as np
import mujoco
import mujoco.viewer

XML = "ur10e_2f85_pose_scene.xml"  

# ---------- load model ----------
here = Path(__file__).resolve().parent
os.chdir(here)
model = mujoco.MjModel.from_xml_path(XML)
data  = mujoco.MjData(model)

# Keep the robot stable for a clean demo
model.opt.gravity[:] = 0, 0, 0               # no gravity
base_qpos = data.qpos[:7].copy()             # freejoint (base) pose snapshot

print("==============================================")
print("[INFO] UR10e Pick & Drop (MuJoCo)")
print(f"[INFO] Model: {XML}")
print("==============================================")

# ---------- helpers ----------
# canonical UR10e joint names in the menagerie
JNT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

def jnt_qpos_index(name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid == -1:
        raise RuntimeError(f"Joint not found: {name}")
    return model.jnt_qposadr[jid]

QIDX = [jnt_qpos_index(n) for n in JNT_NAMES]

def set_arm_qpos(q):
    """Directly set 6 joint positions; keep base fixed; update kinematics."""
    data.qpos[:7] = base_qpos
    for idx, val in zip(QIDX, q):
        data.qpos[idx] = float(val)
    mujoco.mj_forward(model, data)  # recompute kinematics & sensors

def lerp(a, b, t):
    return (1.0 - t) * a + t * b

def move_smooth(q_from, q_to, secs, fps=240, label=None):
    """Linear interpolation in joint space with viewer rendering."""
    steps = max(1, int(secs * fps))
    if label:
        print(f"[INFO] {label}")
    for s in range(steps):
        alpha = (s + 1) / steps
        q = lerp(q_from, q_to, alpha)
        set_arm_qpos(q)
        viewer.sync()
        time.sleep(1.0 / fps)

def degs(q):
    names = ["pan","lift","elbow","w1","w2","w3"]
    return " | ".join(f"{n}:{d:+6.1f}°" for n, d in zip(names, np.rad2deg(q)))

# ---------- waypoints (edit to taste) ----------
q_home = np.array([data.qpos[i] for i in QIDX])

# A simple, believable sequence in radians:
q_above = q_home + np.array([ 0.00, -0.90,  1.40,  0.00,  0.00,  0.00])  # hover above "pick"
q_down  = q_above+ np.array([ 0.00, -0.25,  0.20,  0.00,  0.00,  0.00])  # descend
q_lift  = q_home + np.array([ 0.00, -0.60,  1.10,  0.00,  0.00,  0.00])  # lift after "grasp"
q_move  = q_lift + np.array([ 0.60, -0.10, -0.10,  0.00,  0.00,  0.00])  # translate sideways
q_drop  = q_move + np.array([ 0.00, -0.25,  0.20,  0.00,  0.00,  0.00])  # descend to "drop"

# ---------- run viewer & routine ----------
with mujoco.viewer.launch_passive(model, data) as viewer:
    # ---- Camera setup (zoomed-out, nice angle) ----
    cam = viewer.cam
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.5, 0.0, 0.4]   # center of view (x,y,z) — tweak to taste
    cam.distance  = 4.5               # bigger = farther away
    cam.azimuth   = 110               # rotate around vertical axis (deg)
    cam.elevation = -25               # tilt down (deg)

    print(f"[INFO] Home pose: {degs(q_home)}")
    time.sleep(0.3)

    # ---- Pick & drop routine (slow it down a bit) ----
    move_smooth(q_home,  q_above, secs=4.0, label="Moving above pick position…")
    move_smooth(q_above, q_down,  secs=2.5, label="Lowering…")
    print("[INFO] Closing gripper (visual only)")
    move_smooth(q_down,  q_down,  secs=1.2)

    move_smooth(q_down,  q_lift,  secs=2.5, label="Lifting…")
    move_smooth(q_lift,  q_move,  secs=3.0, label="Moving to drop location…")
    move_smooth(q_move,  q_drop,  secs=2.2, label="Lowering to drop…")
    print("[INFO] Opening gripper (visual only)")
    move_smooth(q_drop,  q_drop,  secs=1.2)

    move_smooth(q_drop,  q_home,  secs=3.0, label="Returning home…")
    print("[INFO] Routine complete. 🏁")

    # ---- Linger at the end so the window stays up ----
    t0 = time.time()
    while time.time() - t0 < 20 and viewer.is_running():
        set_arm_qpos(q_home)
        viewer.sync()
        time.sleep(0.01)


print("[INFO] Routine complete. 🏁")
