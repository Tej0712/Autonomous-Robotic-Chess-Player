from dataclasses import dataclass, field
import numpy as np
import mujoco

@dataclass
class BoardKinematics:
    model: mujoco.MjModel
    data: mujoco.MjData
    board_body: str = "chess_board"
    square_size: float = 0.037          # meters between square centers
    origin_square: str = "a1"           # reference square
    origin_offset: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.02]))  # +Z above board plane
    x_dir: int = +1                     # +X files a→h
    y_dir: int = +1                     # +Y ranks 1→8
    yaw_rad: float = 0.0                # board rotation about Z

    def _board_pose(self):
        bid = self.model.body(self.board_body).id
        mujoco.mj_forward(self.model, self.data)
        p = self.data.xpos[bid].copy()
        R = self.data.xmat[bid].reshape(-1, 3, 3)[0].copy()
        return p, R

    def pose_for_square(self, sq: str, z_above: float = 0.10):
        files = "abcdefgh"; ranks = "12345678"
        f = files.index(sq[0]); r = ranks.index(sq[1])
        of = files.index(self.origin_square[0]); orr = ranks.index(self.origin_square[1])
        dx = (f - of) * self.square_size * self.x_dir
        dy = (r - orr) * self.square_size * self.y_dir
        c, s = np.cos(self.yaw_rad), np.sin(self.yaw_rad)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        pb, Rb = self._board_pose()
        p = pb + Rz @ np.array([dx, dy, 0.0]) + self.origin_offset + np.array([0, 0, z_above])
        R = Rb @ Rz
        return p, R
