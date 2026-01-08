#!/usr/bin/env python3
"""
Type definitions for robot control
"""

from typing import List, Tuple, Union
import numpy as np

# Vector types
Vec2 = Tuple[float, float]
Vec3 = Tuple[float, float, float]
Vec4 = Tuple[float, float, float, float]

# Matrix types
Mat2x2 = Tuple[Vec2, Vec2]
Mat3x3 = Tuple[Vec3, Vec3, Vec3]
Mat4x4 = Tuple[Vec4, Vec4, Vec4, Vec4]

# Array types
Array2D = np.ndarray
Array3D = np.ndarray

# Joint types
JointAngles = List[float]
JointVelocities = List[float]
JointTorques = List[float]

# Pose types
Pose = Tuple[Vec3, Vec3]  # (position, orientation)
Transform = Mat4x4

# Robot specific types
UR10eJointAngles = Tuple[float, float, float, float, float, float]
RobotiqGripperPosition = float  # 0.0 to 0.8

# Chess specific types
ChessSquare = str  # e.g., "e4"
ChessMove = Tuple[ChessSquare, ChessSquare]  # (from, to)
