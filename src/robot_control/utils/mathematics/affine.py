#!/usr/bin/env python3
"""
Affine transformation utilities for robot control

Author: Abhay Prasanna Rao
Date: 2025-10-23
Version: 1.0
"""

from typing import List, Union
import numpy as np
from ...types import Mat3x3, Mat4x4, Vec3, Vec4

def rot_2d_mat3(theta: float) -> Mat3x3:
    """
    Construct a 2D rotation matrix R ∈ SE(2) in homogeneous coordinates.

    Returns a 3×3 matrix in SE(2), representing a counter-clockwise rotation by `theta` radians.
    The top-left 2×2 block belongs to SO(2).
    """
    c, s = np.cos(theta), np.sin(theta)
    return np.array(
        [[c, -s, 0],
         [s, c, 0],
         [0, 0, 1]],
        dtype=np.float64
    )

def scale_2d_mat3(scale: float) -> Mat3x3:
    """
    Construct a 2D isotropic scaling matrix M ∈ GL(3) in homogeneous coordinates.
    """
    return np.array(
        [[scale, 0, 0],
         [0, scale, 0],
         [0, 0, 1]],
        dtype=np.float64
    )

def shear_2d_mat3(shear: float) -> Mat3x3:
    """
    Construct a 2D shear matrix S ∈ Aff(2) along the x-axis in homogeneous coordinates.
    """
    return np.array(
        [[1, shear, 0],
         [0, 1, 0],
         [0, 0, 1]],
        dtype=np.float64
    )

def transl_2d_mat3(tx: float, ty: float) -> Mat3x3:
    """
    Construct a 2D translation matrix in homogeneous coordinates T ∈ SE(2).
    """
    return np.array(
        [[1, 0, tx],
         [0, 1, ty],
         [0, 0, 1]],
        dtype=np.float64
    )

def shift_origin_mat3(cx: float, cy: float) -> Mat3x3:
    """
    Construct a 2D matrix that shifts the origin to (cx, cy).
    """
    return transl_2d_mat3(-cx, -cy)

def unshift_origin_mat3(cx: float, cy: float) -> Mat3x3:
    """
    Construct a 2D matrix that shifts the origin back from (cx, cy).
    """
    return transl_2d_mat3(cx, cy)

def compose_mat3(matrices: List[Mat3x3]) -> Mat3x3:
    """
    Compose multiple 3×3 matrices from left to right.
    """
    result = np.eye(3, dtype=np.float64)
    for matrix in matrices:
        result = result @ matrix
    return result

def rot_azimuth_so3(azimuth: float) -> Mat3x3:
    """
    Construct a 3D rotation matrix about the Z-axis (azimuth).
    """
    c, s = np.cos(azimuth), np.sin(azimuth)
    return np.array(
        [[c, -s, 0],
         [s, c, 0],
         [0, 0, 1]],
        dtype=np.float64
    )

def rot_pitch_so3(pitch: float) -> Mat3x3:
    """
    Construct a 3D rotation matrix about the Y-axis (pitch).
    """
    c, s = np.cos(pitch), np.sin(pitch)
    return np.array(
        [[c, 0, s],
         [0, 1, 0],
         [-s, 0, c]],
        dtype=np.float64
    )

def se3_rigid_mat4(R: Mat3x3, t: Vec3) -> Mat4x4:
    """
    Construct a 4×4 rigid transformation matrix from rotation and translation.
    """
    return np.array(
        [[R[0, 0], R[0, 1], R[0, 2], t[0]],
         [R[1, 0], R[1, 1], R[1, 2], t[1]],
         [R[2, 0], R[2, 1], R[2, 2], t[2]],
         [0, 0, 0, 1]],
        dtype=np.float64
    )
