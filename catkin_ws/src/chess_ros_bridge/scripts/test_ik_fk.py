#!/usr/bin/env python3
"""
Test script for IK/FK solver
Tests inverse and forward kinematics by:
1. Getting b1 hover position from waypoints
2. Using FK to compute 3D position
3. Calculating position 1 square above (b2)
4. Using IK to solve for joint angles
5. Using FK to verify the solution
6. Moving the robot to the calculated position
"""

import rospy
import sys
import os
import numpy as np
from pathlib import Path

script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir))

from waypoint_manager import WaypointManager, find_project_root

workspace_root = find_project_root()
sys.path.insert(0, str(workspace_root / "src"))
from move_robot_manual import ManualRobotMover
from robot_control.kinematics.forward_kinematics import ur10e_forward_kinematics
from robot_control.kinematics.inverse_kinematics import ur10e_partial_inverse_kinematics
from robot_control.kinematics.joint_vector import JointVector

SQUARE_SIZE = 0.037

def square_to_offset(square: str) -> tuple:
    """Convert chess square to file/rank indices"""
    square = square.lower().strip()
    if len(square) != 2:
        raise ValueError(f"Invalid square: {square}")
    
    file = "abcdefgh".index(square[0])
    rank = int(square[1]) - 1
    return file, rank

def get_square_offset(from_square: str, to_square: str) -> tuple:
    """Get offset in squares between two chess squares"""
    from_file, from_rank = square_to_offset(from_square)
    to_file, to_rank = square_to_offset(to_square)
    
    file_offset = to_file - from_file
    rank_offset = to_rank - from_rank
    
    return file_offset, rank_offset

def test_ik_fk(base_square: str = "b1", target_square: str = "b2", test_movement: bool = True):
    """
    Test IK/FK solver by moving from base_square to target_square
    
    Args:
        base_square: Starting square (default: "b1")
        target_square: Target square (default: "b2" - one square above b1)
        test_movement: If True, actually move the robot (default: True)
    """
    print("=" * 70)
    print("IK/FK SOLVER TEST")
    print("=" * 70)
    print(f"Base square: {base_square}")
    print(f"Target square: {target_square}")
    print()
    
    manager = WaypointManager()
    mover = ManualRobotMover()
    
    base_square = base_square.lower().strip()
    target_square = target_square.lower().strip()
    
    print(f"[STEP 1] Getting {base_square} hover waypoint...")
    base_hover_joints = manager.get_square_waypoint(base_square, "hover")
    
    if base_hover_joints is None:
        rospy.logerr(f"Waypoint not found for {base_square} hover")
        print(f"\nAvailable squares: {manager.list_chess_squares()}")
        return False
    
    print(f"  Joint angles: {[f'{j:.4f}' for j in base_hover_joints]}")
    
    print(f"\n[STEP 2] Computing FK for {base_square} hover...")
    base_joint_vector = JointVector.from_topic(base_hover_joints)
    base_joint_array = base_joint_vector.as_np()
    
    base_positions = ur10e_forward_kinematics(base_joint_array)
    base_ee_position = base_positions[-1]
    
    print(f"  End-effector position: ({base_ee_position[0]:.4f}, {base_ee_position[1]:.4f}, {base_ee_position[2]:.4f})")
    
    print(f"\n[STEP 3] Calculating target position for {target_square}...")
    file_offset, rank_offset = get_square_offset(base_square, target_square)
    
    print(f"  Square offset: file={file_offset:+d}, rank={rank_offset:+d}")
    print(f"  Physical offset: x={file_offset * SQUARE_SIZE:.4f}m, y={rank_offset * SQUARE_SIZE:.4f}m")
    
    target_ee_position = base_ee_position.copy()
    target_ee_position[0] += file_offset * SQUARE_SIZE
    target_ee_position[1] += rank_offset * SQUARE_SIZE
    
    print(f"  Target end-effector position: ({target_ee_position[0]:.4f}, {target_ee_position[1]:.4f}, {target_ee_position[2]:.4f})")
    
    target_hover_joints = manager.get_square_waypoint(target_square, "hover")
    if target_hover_joints is not None:
        print(f"\n[STEP 3.5] Found saved waypoint for {target_square} hover (for comparison)")
        target_joint_vector_saved = JointVector.from_topic(target_hover_joints)
        target_positions_saved = ur10e_forward_kinematics(target_joint_vector_saved.as_np())
        target_ee_position_saved = target_positions_saved[-1]
        print(f"  Saved waypoint EE position: ({target_ee_position_saved[0]:.4f}, {target_ee_position_saved[1]:.4f}, {target_ee_position_saved[2]:.4f})")
        print(f"  Position difference: ({target_ee_position[0] - target_ee_position_saved[0]:.4f}, "
              f"{target_ee_position[1] - target_ee_position_saved[1]:.4f}, "
              f"{target_ee_position[2] - target_ee_position_saved[2]:.4f})")
    
    print(f"\n[STEP 4] Solving IK for target position...")
    target_pos = (target_ee_position[0], target_ee_position[1], target_ee_position[2])
    
    try:
        ik_solution = ur10e_partial_inverse_kinematics(
            target_pos=target_pos,
            initial_q_hat=base_joint_vector,
            bone_joints_lower_bounds=[-np.pi, -np.pi, -np.pi],
            bone_joints_upper_bounds=[np.pi, np.pi, np.pi],
            tol=1e-5,
            max_iter=10000
        )
        
        ik_joint_angles = ik_solution.as_list()
        print(f"  IK solution (as_list): {[f'{j:.4f}' for j in ik_joint_angles]}")
        print(f"  IK solution (as_command): {[f'{j:.4f}' for j in ik_solution.as_command()]}")
        
    except Exception as e:
        rospy.logerr(f"IK solve failed: {e}")
        import traceback
        rospy.logerr(traceback.format_exc())
        return False
    
    print(f"\n[STEP 5] Verifying IK solution with FK...")
    ik_joint_array = ik_solution.as_np()
    verify_positions = ur10e_forward_kinematics(ik_joint_array)
    verify_ee_position = verify_positions[-1]
    
    error = np.linalg.norm(verify_ee_position - target_ee_position)
    print(f"  Verified EE position: ({verify_ee_position[0]:.4f}, {verify_ee_position[1]:.4f}, {verify_ee_position[2]:.4f})")
    print(f"  Target EE position:    ({target_ee_position[0]:.4f}, {target_ee_position[1]:.4f}, {target_ee_position[2]:.4f})")
    print(f"  Position error: {error:.6f}m ({error*1000:.3f}mm)")
    
    if error > 0.001:
        rospy.logwarn(f"Warning: IK/FK verification error is {error*1000:.3f}mm (expected < 1mm)")
    else:
        print(f"  IK/FK verification passed!")
    
    if target_hover_joints is not None:
        print(f"\n[STEP 5.5] Comparing with saved waypoint...")
        joint_diff = np.array(ik_joint_angles) - np.array(target_hover_joints)
        max_joint_diff = np.max(np.abs(joint_diff))
        print(f"  Max joint angle difference: {max_joint_diff:.4f} rad ({np.degrees(max_joint_diff):.2f}°)")
        print(f"  Joint differences: {[f'{d:.4f}' for d in joint_diff]}")
    
    if not test_movement:
        print(f"\n[SKIPPED] Robot movement (test_movement=False)")
        return True
    
    print(f"\n[STEP 6] Moving robot to calculated position...")
    print(f"  This will move from {base_square} hover to {target_square} hover")
    
    response = input("  Proceed with movement? (y/n): ").strip().lower()
    if response != 'y':
        print("  Movement cancelled by user")
        return True
    
    print(f"  Moving to {target_square} hover position...")
    success = mover.move_to_joints(ik_solution.as_command(), duration=5.0)
    
    if success:
        print(f"\n[SUCCESS] Robot moved to {target_square} hover position!")
        print(f"  You can verify the position matches the expected {target_square} hover")
        
        if target_hover_joints is not None:
            response = input(f"\n  Move to saved {target_square} hover waypoint for comparison? (y/n): ").strip().lower()
            if response == 'y':
                print(f"  Moving to saved {target_square} hover waypoint...")
                mover.move_to_joints(target_hover_joints, duration=5.0)
                print(f"  Compare the two positions to verify IK solution accuracy")
        
        return True
    else:
        rospy.logerr("Movement failed!")
        return False

def main():
    base_square = "b1"
    target_square = "b2"
    test_movement = True
    
    args = sys.argv[1:]
    
    if "--help" in args or "-h" in args:
        print("Usage:")
        print("  rosrun chess_ros_bridge test_ik_fk.py [base_square] [target_square] [--no-move]")
        print("\nExamples:")
        print("  rosrun chess_ros_bridge test_ik_fk.py")
        print("    Tests b1 -> b2 (default)")
        print("  rosrun chess_ros_bridge test_ik_fk.py a1 a2")
        print("    Tests a1 -> a2")
        print("  rosrun chess_ros_bridge test_ik_fk.py --no-move")
        print("    Tests IK/FK without moving robot")
        sys.exit(0)
    
    if "--no-move" in args:
        test_movement = False
        args.remove("--no-move")
    
    if len(args) >= 1:
        base_square = args[0]
    if len(args) >= 2:
        target_square = args[1]
    
    try:
        success = test_ik_fk(base_square, target_square, test_movement)
        sys.exit(0 if success else 1)
    except rospy.ROSInterruptException:
        pass
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        rospy.logerr(f"Error: {e}")
        import traceback
        rospy.logerr(traceback.format_exc())
        sys.exit(1)

if __name__ == '__main__':
    rospy.init_node('test_ik_fk', anonymous=True)
    main()

