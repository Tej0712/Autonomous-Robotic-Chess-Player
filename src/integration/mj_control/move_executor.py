from dataclasses import dataclass
from .mj_arm_controller import MujocoArm
from .waypoint_planner import MoveWaypoints

@dataclass
class ExecConfig:
    secs_per_segment: float = 0.6
    preview: bool = True

class MoveExecutor:
    def __init__(self, arm: MujocoArm, board_kin, cfg=ExecConfig()):
        self.arm = arm
        self.wp  = MoveWaypoints(board_kin)
        self.cfg = cfg

    def execute_move(self, uci: str, captured: bool = False):
        for p, R, grip in self.wp.plan(uci, captured=captured):
            self.arm.set_gripper(grip == "close")
            self.arm.go_cartesian(p, R, secs=self.cfg.secs_per_segment, preview=self.cfg.preview)
        return True
