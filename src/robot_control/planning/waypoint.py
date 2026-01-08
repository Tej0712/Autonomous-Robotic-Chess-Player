#!/usr/bin/env python3
"""
Waypoint definitions for chess robot movement
"""

from dataclasses import dataclass
from typing import List, Tuple
from ..kinematics.joint_vector import JointVector
from ..types import Vec3

@dataclass
class Waypoint:
    """Represents a waypoint for robot movement"""
    label: str
    position: Vec3
    joint_angles: JointVector
    
    def get_joint_list(self) -> List[float]:
        """Get joint angles as a list"""
        return self.joint_angles.as_list()
