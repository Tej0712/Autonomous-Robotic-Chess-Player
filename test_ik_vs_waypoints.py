#!/usr/bin/env python3
"""
Test script to compare IK solutions with saved waypoints
Shows how IK solver handles wrist joints and whether it matches saved waypoints
"""

import sys
import json
import numpy as np
from pathlib import Path

workspace_root = Path(__file__).parent
sys.path.insert(0, str(workspace_root / "src"))

from robot_control.kinematics.forward_kinematics import ur10e_forward_kinematics
from robot_control.kinematics.inverse_kinematics import ur10e_partial_inverse_kinematics
from robot_control.kinematics.joint_vector import JointVector

def analyze_wrist_joints(shoulder_lift, elbow):
    """Calculate what wrist joints IK solver will set"""
    wrist_1 = -np.pi/2 - shoulder_lift - elbow
    wrist_2 = -np.pi/2
    wrist_3 = 0.0
    return wrist_1, wrist_2, wrist_3

def compare_ik_vs_waypoint(square_name, waypoint_type="hover"):
    """Compare IK solution with saved waypoint for a given square"""
    
    waypoint_file = workspace_root / "config" / "chess_square_waypoints.json"
    
    if not waypoint_file.exists():
        print(f"Error: Waypoint file not found: {waypoint_file}")
        return
    
    with open(waypoint_file, 'r') as f:
        waypoints = json.load(f)
    
    if square_name not in waypoints:
        print(f"Error: Square '{square_name}' not found in waypoints")
        print(f"Available squares: {list(waypoints.keys())}")
        return
    
    if waypoint_type not in waypoints[square_name]:
        print(f"Error: Waypoint type '{waypoint_type}' not found for {square_name}")
        print(f"Available types: {list(waypoints[square_name].keys())}")
        return
    
    saved_joints = waypoints[square_name][waypoint_type]
    print(f"\n{'='*70}")
    print(f"Comparing IK Solution vs Saved Waypoint: {square_name}_{waypoint_type}")
    print(f"{'='*70}\n")
    
    saved_joint_vector = JointVector.from_list(saved_joints)
    print(f"Saved Waypoint Joint Angles:")
    print(f"  shoulder_pan:  {saved_joint_vector.shoulder_pan:8.4f} rad ({np.degrees(saved_joint_vector.shoulder_pan):7.2f}°)")
    print(f"  shoulder_lift: {saved_joint_vector.shoulder_lift:8.4f} rad ({np.degrees(saved_joint_vector.shoulder_lift):7.2f}°)")
    print(f"  elbow:        {saved_joint_vector.elbow:8.4f} rad ({np.degrees(saved_joint_vector.elbow):7.2f}°)")
    print(f"  wrist_1:      {saved_joint_vector.wrist_1:8.4f} rad ({np.degrees(saved_joint_vector.wrist_1):7.2f}°)")
    print(f"  wrist_2:      {saved_joint_vector.wrist_2:8.4f} rad ({np.degrees(saved_joint_vector.wrist_2):7.2f}°)")
    print(f"  wrist_3:      {saved_joint_vector.wrist_3:8.4f} rad ({np.degrees(saved_joint_vector.wrist_3):7.2f}°)")
    
    saved_positions = ur10e_forward_kinematics(saved_joint_vector.as_np())
    saved_ee_pos = saved_positions[-1]
    print(f"\nSaved Waypoint End-Effector Position:")
    print(f"  X: {saved_ee_pos[0]:.6f} m")
    print(f"  Y: {saved_ee_pos[1]:.6f} m")
    print(f"  Z: {saved_ee_pos[2]:.6f} m")
    
    print(f"\n{'─'*70}")
    print("IK Solver Behavior:")
    print(f"{'─'*70}")
    print("The IK solver solves for ONLY the first 3 joints (shoulder_pan, shoulder_lift, elbow)")
    print("Then it automatically sets wrist joints using these formulas:")
    print("  wrist_1 = -π/2 - shoulder_lift - elbow  (keeps end-effector level)")
    print("  wrist_2 = -π/2                          (keeps gripper pointing down)")
    print("  wrist_3 = 0                             (no rotation)")
    
    expected_wrist_1, expected_wrist_2, expected_wrist_3 = analyze_wrist_joints(
        saved_joint_vector.shoulder_lift, 
        saved_joint_vector.elbow
    )
    
    print(f"\nExpected Wrist Joints (based on saved shoulder_lift and elbow):")
    print(f"  wrist_1: {expected_wrist_1:8.4f} rad ({np.degrees(expected_wrist_1):7.2f}°)")
    print(f"  wrist_2: {expected_wrist_2:8.4f} rad ({np.degrees(expected_wrist_2):7.2f}°)")
    print(f"  wrist_3: {expected_wrist_3:8.4f} rad ({np.degrees(expected_wrist_3):7.2f}°)")
    
    print(f"\nDifferences from Saved Waypoint:")
    wrist_1_diff = expected_wrist_1 - saved_joint_vector.wrist_1
    wrist_2_diff = expected_wrist_2 - saved_joint_vector.wrist_2
    wrist_3_diff = expected_wrist_3 - saved_joint_vector.wrist_3
    print(f"  wrist_1 difference: {wrist_1_diff:8.4f} rad ({np.degrees(wrist_1_diff):7.2f}°)")
    print(f"  wrist_2 difference: {wrist_2_diff:8.4f} rad ({np.degrees(wrist_2_diff):7.2f}°)")
    print(f"  wrist_3 difference: {wrist_3_diff:8.4f} rad ({np.degrees(wrist_3_diff):7.2f}°)")
    
    print(f"\n{'─'*70}")
    print("Solving IK for the saved waypoint's end-effector position...")
    print(f"{'─'*70}")
    
    try:
        ik_solution = ur10e_partial_inverse_kinematics(
            target_pos=(saved_ee_pos[0], saved_ee_pos[1], saved_ee_pos[2]),
            initial_q_hat=saved_joint_vector,
            bone_joints_lower_bounds=[-np.pi, -np.pi, -np.pi],
            bone_joints_upper_bounds=[np.pi, np.pi, np.pi],
            tol=1e-5,
            max_iter=10000
        )
        
        print(f"\nIK Solution Joint Angles:")
        print(f"  shoulder_pan:  {ik_solution.shoulder_pan:8.4f} rad ({np.degrees(ik_solution.shoulder_pan):7.2f}°)")
        print(f"  shoulder_lift: {ik_solution.shoulder_lift:8.4f} rad ({np.degrees(ik_solution.shoulder_lift):7.2f}°)")
        print(f"  elbow:        {ik_solution.elbow:8.4f} rad ({np.degrees(ik_solution.elbow):7.2f}°)")
        print(f"  wrist_1:      {ik_solution.wrist_1:8.4f} rad ({np.degrees(ik_solution.wrist_1):7.2f}°)")
        print(f"  wrist_2:      {ik_solution.wrist_2:8.4f} rad ({np.degrees(ik_solution.wrist_2):7.2f}°)")
        print(f"  wrist_3:      {ik_solution.wrist_3:8.4f} rad ({np.degrees(ik_solution.wrist_3):7.2f}°)")
        
        ik_positions = ur10e_forward_kinematics(ik_solution.as_np())
        ik_ee_pos = ik_positions[-1]
        
        print(f"\nIK Solution End-Effector Position:")
        print(f"  X: {ik_ee_pos[0]:.6f} m")
        print(f"  Y: {ik_ee_pos[1]:.6f} m")
        print(f"  Z: {ik_ee_pos[2]:.6f} m")
        
        position_error = np.linalg.norm(ik_ee_pos - saved_ee_pos)
        print(f"\nPosition Error: {position_error:.6f} m ({position_error*1000:.3f} mm)")
        
        if position_error < 0.001:
            print("  Position matches within 1mm!")
        else:
            print(f"  WARNING: Position difference: {position_error*1000:.3f}mm")
        
        joint_diff = np.array(ik_solution.as_list()) - np.array(saved_joints)
        max_joint_diff = np.max(np.abs(joint_diff))
        print(f"\nJoint Angle Differences:")
        print(f"  Max difference: {max_joint_diff:.4f} rad ({np.degrees(max_joint_diff):.2f}°)")
        print(f"  shoulder_pan:  {joint_diff[0]:8.4f} rad ({np.degrees(joint_diff[0]):7.2f}°)")
        print(f"  shoulder_lift: {joint_diff[1]:8.4f} rad ({np.degrees(joint_diff[1]):7.2f}°)")
        print(f"  elbow:        {joint_diff[2]:8.4f} rad ({np.degrees(joint_diff[2]):7.2f}°)")
        print(f"  wrist_1:      {joint_diff[3]:8.4f} rad ({np.degrees(joint_diff[3]):7.2f}°)")
        print(f"  wrist_2:      {joint_diff[4]:8.4f} rad ({np.degrees(joint_diff[4]):7.2f}°)")
        print(f"  wrist_3:      {joint_diff[5]:8.4f} rad ({np.degrees(joint_diff[5]):7.2f}°)")
        
        print(f"\n{'='*70}")
        print("Summary:")
        print(f"{'='*70}")
        print("IK solver solves for position correctly (should match within 1mm)")
        print("WARNING: Wrist joints may differ from saved waypoints")
        print("  - Saved waypoints were manually calibrated")
        print("  - IK solver uses automatic wrist joint calculation")
        print("  - Both achieve the same end-effector POSITION")
        print("  - Wrist joint differences are for fine-tuning orientation")
        print(f"\n{'='*70}\n")
        
    except Exception as e:
        print(f"Error solving IK: {e}")
        import traceback
        traceback.print_exc()

def main():
    if len(sys.argv) < 2:
        print("Usage: python test_ik_vs_waypoints.py <square> [hover|drop]")
        print("\nExamples:")
        print("  python test_ik_vs_waypoints.py a1")
        print("  python test_ik_vs_waypoints.py a1 hover")
        print("  python test_ik_vs_waypoints.py a1 drop")
        sys.exit(1)
    
    square = sys.argv[1].lower()
    waypoint_type = sys.argv[2].lower() if len(sys.argv) > 2 else "hover"
    
    compare_ik_vs_waypoint(square, waypoint_type)

if __name__ == '__main__':
    main()

