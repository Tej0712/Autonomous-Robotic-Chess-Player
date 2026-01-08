from dataclasses import dataclass

@dataclass
class LiftProfile:
    pre: float = 0.10
    approach: float = 0.02
    grasp: float = 0.00
    lift: float = 0.10
    transit: float = 0.12
    place: float = 0.00
    retreat: float = 0.10

class MoveWaypoints:
    def __init__(self, board_kin, lift=LiftProfile()):
        self.bk = board_kin
        self.lift = lift

    def plan(self, uci: str, captured: bool = False):
        src, dst = uci[:2], uci[2:4]
        p_src_pre, R = self.bk.pose_for_square(src, self.lift.pre)
        p_src_app, _ = self.bk.pose_for_square(src, self.lift.approach)
        p_src_gr, _  = self.bk.pose_for_square(src, self.lift.grasp)
        p_src_lft, _ = self.bk.pose_for_square(src, self.lift.lift)
        p_mid, _     = self.bk.pose_for_square(src, self.lift.transit)
        p_dst_pre, _ = self.bk.pose_for_square(dst, self.lift.pre)
        p_dst_plc, _ = self.bk.pose_for_square(dst, self.lift.place)
        p_dst_ret, _ = self.bk.pose_for_square(dst, self.lift.retreat)

        return [
            (p_src_pre, R, "open"),
            (p_src_app, R, "open"),
            (p_src_gr , R, "close"),
            (p_src_lft, R, "close"),
            (p_mid    , R, "close"),
            (p_dst_pre, R, "close"),
            (p_dst_plc, R, "open"),
            (p_dst_ret, R, "open"),
        ]
