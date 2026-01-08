from dataclasses import dataclass
from typing import List, Union
import numpy as np
import mujoco

@dataclass
class ArmConfig:
    xml_path: str = "data/robot_models/chess_scene.xml"
    ee_site: str = "ee_site"               
    gripper_act: Union[str, List[str]] = "fingers_actuator"  

    ctrl_rate_hz: int = 240
    ik_iters: int = 120
    ik_damping: float = 1e-2
    pos_tol: float = 1e-3
    rot_tol: float = 5 * np.pi / 180

class MujocoArm:
    def __init__(self, cfg: ArmConfig):
        self.cfg = cfg
        self.model = mujoco.MjModel.from_xml_path(cfg.xml_path)
        self.data = mujoco.MjData(self.model)
        self.viewer = None

        # --- resolve site id ---
        try:
            self.ee_id = self.model.site(cfg.ee_site).id
        except Exception:
            # Helpful dump if name is wrong
            names = [self.model.site(i).name for i in range(self.model.nsite)]
            raise ValueError(f"EE site '{cfg.ee_site}' not found. Available sites: {names}")

        # --- resolve actuator id(s) ---
        if isinstance(cfg.gripper_act, str):
            cfg.gripper_act = [cfg.gripper_act]
        self.grip_ids = []
        bad = []
        for name in cfg.gripper_act:
            try:
                self.grip_ids.append(self.model.actuator(name).id)
            except Exception:
                bad.append(name)
        if bad:
            names = [self.model.actuator(i).name for i in range(self.model.nactuator)]
            raise ValueError(f"Actuator(s) {bad} not found. Available actuators: {names}")

        self.dt = 1.0 / cfg.ctrl_rate_hz

    # ---------- sim ----------
    def step(self):
        mujoco.mj_step(self.model, self.data)

    def render(self):
        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.sync()

    # ---------- gripper ----------
    def set_gripper(self, close: bool):
        # Many models use ctrlrange ~ [0, 1] or [0, 255]. We’ll set “high” or “low”
        high, low = 1.0, 0.0
        val = high if close else low
        for aid in self.grip_ids:
            self.data.ctrl[aid] = val

    # ---------- kinematics ----------
    def ee_pose(self):
        mujoco.mj_forward(self.model, self.data)
        p = self.data.site_xpos[self.ee_id].copy()
        R = self.data.site_xmat[self.ee_id].reshape(3, 3).copy()
        return p, R

    def _jac_site(self):
        Jp = np.zeros((3, self.model.nv))
        Jr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, Jp, Jr, self.ee_id)
        return Jp, Jr

    @staticmethod
    def _rot_err(Rt, Rc):
        Re = Rt @ Rc.T
        a = np.arccos(np.clip((np.trace(Re) - 1) / 2, -1, 1))
        if a < 1e-8:
            return np.zeros(3)
        axis = np.array([
            Re[2, 1] - Re[1, 2],
            Re[0, 2] - Re[2, 0],
            Re[1, 0] - Re[0, 1],
        ]) / (2 * np.sin(a))
        return axis * a

    def ik_to(self, p_t, R_t):
        for _ in range(self.cfg.ik_iters):
            p, R = self.ee_pose()
            dp = p_t - p
            dr = self._rot_err(R_t, R)
            if np.linalg.norm(dp) < self.cfg.pos_tol and np.linalg.norm(dr) < self.cfg.rot_tol:
                return True
            Jp, Jr = self._jac_site()
            J = np.vstack([Jp, Jr])                 # 6 x nv
            e = np.hstack([dp, dr])                 # 6
            lam2 = self.cfg.ik_damping ** 2
            dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), e)
            self.data.qpos[:self.model.nq] += dq[:self.model.nq]
        return False

    def go_cartesian(self, p_t, R_t, secs=0.6, preview=True):
        steps = max(2, int(secs / self.dt))
        for _ in range(steps):
            self.ik_to(p_t, R_t)
            self.step()
            if preview:
                self.render()
