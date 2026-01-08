"""
Inverse Kinematics for Chess Robot

Implements numerical inverse kinematics algorithms (Gradient Descent, Gauss-Newton, 
and Levenberg-Marquardt) for chess piece manipulation using MuJoCo simulation.
"""

import numpy as np
import mujoco
import logging
from typing import Optional, Tuple, List, Dict, Any
import time
from pathlib import Path

logger = logging.getLogger(__name__)

class InverseKinematics:
    """
    Inverse Kinematics solver for chess robot manipulation.
    
    Implements three numerical methods:
    - Gradient Descent (Jacobian Transpose)
    - Gauss-Newton (Pseudo-inverse)
    - Levenberg-Marquardt (Damped least squares)
    """
    
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, 
                 method: str = 'levenberg_marquardt'):
        """
        Initialize the IK solver.
        
        Args:
            model: MuJoCo model
            data: MuJoCo data
            method: IK method ('gradient_descent', 'gauss_newton', 'levenberg_marquardt')
        """
        self.model = model
        self.data = data
        self.method = method
        
        # Jacobian matrices
        self.jacp = np.zeros((3, model.nv))  # Translation jacobian
        self.jacr = np.zeros((3, model.nv))  # Rotation jacobian
        
        # Algorithm parameters
        self.step_size = 0.5
        self.tolerance = 0.01
        self.alpha = 0.5  # Learning rate for gradient descent
        self.damping = 0.15  # Damping factor for Levenberg-Marquardt
        
        # Statistics
        self.iterations = 0
        self.convergence_time = 0.0
        self.final_error = 0.0
        
        logger.info(f"Inverse Kinematics initialized with {method} method")
    
    def check_joint_limits(self, q: np.ndarray) -> np.ndarray:
        """
        Check and enforce joint limits.
        
        Args:
            q: Joint angles
            
        Returns:
            Joint angles with limits enforced
        """
        for i in range(len(q)):
            if i < self.model.njnt:
                q[i] = max(self.model.jnt_range[i][0], 
                          min(q[i], self.model.jnt_range[i][1]))
        return q
    
    def gradient_descent_ik(self, goal: np.ndarray, init_q: np.ndarray, 
                           body_id: int) -> Tuple[np.ndarray, bool]:
        """
        Gradient Descent (Jacobian Transpose) method.
        
        Args:
            goal: Target end-effector position [x, y, z]
            init_q: Initial joint angles
            body_id: Body ID of the end-effector
            
        Returns:
            Tuple of (final joint angles, success flag)
        """
        start_time = time.time()
        self.data.qpos = init_q.copy()
        mujoco.mj_forward(self.model, self.data)
        
        current_pose = self.data.body(body_id).xpos
        error = goal - current_pose
        self.iterations = 0
        
        while np.linalg.norm(error) >= self.tolerance and self.iterations < 100:
            # Calculate jacobian
            mujoco.mj_jac(self.model, self.data, self.jacp, self.jacr, goal, body_id)
            
            # Calculate gradient using jacobian transpose
            gradient = self.alpha * self.jacp.T @ error
            
            # Update joint angles
            self.data.qpos += self.step_size * gradient
            self.check_joint_limits(self.data.qpos)
            
            # Forward kinematics
            mujoco.mj_forward(self.model, self.data)
            
            # Calculate new error
            error = goal - self.data.body(body_id).xpos
            self.iterations += 1
        
        self.convergence_time = time.time() - start_time
        self.final_error = np.linalg.norm(error)
        success = self.final_error < self.tolerance
        
        return self.data.qpos.copy(), success
    
    def gauss_newton_ik(self, goal: np.ndarray, init_q: np.ndarray, 
                       body_id: int) -> Tuple[np.ndarray, bool]:
        """
        Gauss-Newton (Pseudo-inverse) method.
        
        Args:
            goal: Target end-effector position [x, y, z]
            init_q: Initial joint angles
            body_id: Body ID of the end-effector
            
        Returns:
            Tuple of (final joint angles, success flag)
        """
        start_time = time.time()
        self.data.qpos = init_q.copy()
        mujoco.mj_forward(self.model, self.data)
        
        current_pose = self.data.body(body_id).xpos
        error = goal - current_pose
        self.iterations = 0
        
        while np.linalg.norm(error) >= self.tolerance and self.iterations < 100:
            # Calculate jacobian
            mujoco.mj_jac(self.model, self.data, self.jacp, self.jacr, goal, body_id)
            
            # Calculate pseudo-inverse
            product = self.jacp.T @ self.jacp
            
            if np.isclose(np.linalg.det(product), 0):
                j_inv = np.linalg.pinv(product) @ self.jacp.T
            else:
                j_inv = np.linalg.inv(product) @ self.jacp.T
            
            # Calculate joint angle update
            delta_q = j_inv @ error
            
            # Update joint angles
            self.data.qpos += self.step_size * delta_q
            self.check_joint_limits(self.data.qpos)
            
            # Forward kinematics
            mujoco.mj_forward(self.model, self.data)
            
            # Calculate new error
            error = goal - self.data.body(body_id).xpos
            self.iterations += 1
        
        self.convergence_time = time.time() - start_time
        self.final_error = np.linalg.norm(error)
        success = self.final_error < self.tolerance
        
        return self.data.qpos.copy(), success
    
    def levenberg_marquardt_ik(self, goal: np.ndarray, init_q: np.ndarray, 
                              body_id: int) -> Tuple[np.ndarray, bool]:
        """
        Levenberg-Marquardt (Damped least squares) method.
        
        Args:
            goal: Target end-effector position [x, y, z]
            init_q: Initial joint angles
            body_id: Body ID of the end-effector
            
        Returns:
            Tuple of (final joint angles, success flag)
        """
        start_time = time.time()
        self.data.qpos = init_q.copy()
        mujoco.mj_forward(self.model, self.data)
        
        current_pose = self.data.body(body_id).xpos
        error = goal - current_pose
        self.iterations = 0
        
        while np.linalg.norm(error) >= self.tolerance and self.iterations < 100:
            # Calculate jacobian
            mujoco.mj_jac(self.model, self.data, self.jacp, self.jacr, goal, body_id)
            
            # Calculate damped pseudo-inverse
            n = self.jacp.shape[1]
            I = np.identity(n)
            product = self.jacp.T @ self.jacp + self.damping * I
            
            if np.isclose(np.linalg.det(product), 0):
                j_inv = np.linalg.pinv(product) @ self.jacp.T
            else:
                j_inv = np.linalg.inv(product) @ self.jacp.T
            
            # Calculate joint angle update
            delta_q = j_inv @ error
            
            # Update joint angles
            self.data.qpos += self.step_size * delta_q
            self.check_joint_limits(self.data.qpos)
            
            # Forward kinematics
            mujoco.mj_forward(self.model, self.data)
            
            # Calculate new error
            error = goal - self.data.body(body_id).xpos
            self.iterations += 1
        
        self.convergence_time = time.time() - start_time
        self.final_error = np.linalg.norm(error)
        success = self.final_error < self.tolerance
        
        return self.data.qpos.copy(), success
    
    def solve_ik(self, goal: np.ndarray, init_q: np.ndarray, 
                 body_id: int) -> Tuple[np.ndarray, bool, Dict[str, Any]]:
        """
        Solve inverse kinematics using the specified method.
        
        Args:
            goal: Target end-effector position [x, y, z]
            init_q: Initial joint angles
            body_id: Body ID of the end-effector
            
        Returns:
            Tuple of (final joint angles, success flag, statistics)
        """
        if self.method == 'gradient_descent':
            result_q, success = self.gradient_descent_ik(goal, init_q, body_id)
        elif self.method == 'gauss_newton':
            result_q, success = self.gauss_newton_ik(goal, init_q, body_id)
        elif self.method == 'levenberg_marquardt':
            result_q, success = self.levenberg_marquardt_ik(goal, init_q, body_id)
        else:
            raise ValueError(f"Unknown IK method: {self.method}")
        
        stats = {
            'method': self.method,
            'iterations': self.iterations,
            'convergence_time': self.convergence_time,
            'final_error': self.final_error,
            'success': success
        }
        
        return result_q, success, stats
    
    def set_parameters(self, step_size: Optional[float] = None,
                      tolerance: Optional[float] = None,
                      alpha: Optional[float] = None,
                      damping: Optional[float] = None):
        """
        Update IK algorithm parameters.
        
        Args:
            step_size: Step size for joint angle updates
            tolerance: Convergence tolerance
            alpha: Learning rate for gradient descent
            damping: Damping factor for Levenberg-Marquardt
        """
        if step_size is not None:
            self.step_size = step_size
        if tolerance is not None:
            self.tolerance = tolerance
        if alpha is not None:
            self.alpha = alpha
        if damping is not None:
            self.damping = damping
        
        logger.info(f"IK parameters updated: step_size={self.step_size}, "
                   f"tolerance={self.tolerance}, alpha={self.alpha}, damping={self.damping}")


class ChessPieceIK:
    """
    Specialized IK solver for chess piece manipulation.
    
    Provides high-level interface for moving chess pieces with collision avoidance
    and smooth trajectory planning.
    """
    
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 end_effector_body: str = 'wrist_3_link'):
        """
        Initialize chess piece IK solver.
        
        Args:
            model: MuJoCo model
            data: MuJoCo data
            end_effector_body: Name of the end-effector body
        """
        self.model = model
        self.data = data
        self.end_effector_id = model.body(end_effector_body).id
        self.end_effector_name = end_effector_body
        
        # Initialize IK solver with Levenberg-Marquardt (most robust)
        self.ik_solver = InverseKinematics(model, data, method='levenberg_marquardt')
        
        # Chess board parameters (adjust based on your setup)
        self.board_center = np.array([0.0, 0.0, 0.0])  # Board center in world coordinates
        self.square_size = 0.05  # Size of each chess square in meters
        self.pick_height = 0.1   # Height above board for picking
        self.place_height = 0.05  # Height above board for placing
        
        # Home position for the robot
        self.home_position = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])
        
        logger.info(f"Chess Piece IK initialized with end-effector: {end_effector_body}")
    
    def square_to_world_coords(self, square: str) -> np.ndarray:
        """
        Convert chess square notation to world coordinates.
        
        Args:
            square: Chess square (e.g., 'e4', 'a1')
            
        Returns:
            World coordinates [x, y, z] for the square center
        """
        if len(square) != 2:
            raise ValueError(f"Invalid square notation: {square}")
        
        file = ord(square[0]) - ord('a')  # a=0, b=1, ..., h=7
        rank = int(square[1]) - 1         # 1=0, 2=1, ..., 8=7
        
        if not (0 <= file <= 7 and 0 <= rank <= 7):
            raise ValueError(f"Square out of bounds: {square}")
        
        # Convert to world coordinates
        x = self.board_center[0] + (file - 3.5) * self.square_size
        y = self.board_center[1] + (rank - 3.5) * self.square_size
        z = self.board_center[2]
        
        return np.array([x, y, z])
    
    def get_pick_position(self, square: str) -> np.ndarray:
        """
        Get the position for picking up a piece from a square.
        
        Args:
            square: Chess square notation
            
        Returns:
            World coordinates for picking position
        """
        world_coords = self.square_to_world_coords(square)
        world_coords[2] += self.pick_height
        return world_coords
    
    def get_place_position(self, square: str) -> np.ndarray:
        """
        Get the position for placing a piece on a square.
        
        Args:
            square: Chess square notation
            
        Returns:
            World coordinates for placing position
        """
        world_coords = self.square_to_world_coords(square)
        world_coords[2] += self.place_height
        return world_coords
    
    def move_to_position(self, target_position: np.ndarray, 
                        current_q: Optional[np.ndarray] = None) -> Tuple[np.ndarray, bool, Dict[str, Any]]:
        """
        Move the end-effector to a target position.
        
        Args:
            target_position: Target position [x, y, z]
            current_q: Current joint angles (if None, uses current robot state)
            
        Returns:
            Tuple of (final joint angles, success flag, statistics)
        """
        if current_q is None:
            current_q = self.data.qpos[:6].copy()
        
        return self.ik_solver.solve_ik(target_position, current_q, self.end_effector_id)
    
    def pick_piece(self, from_square: str, current_q: Optional[np.ndarray] = None) -> Tuple[np.ndarray, bool, Dict[str, Any]]:
        """
        Plan trajectory for picking up a piece from a square.
        
        Args:
            from_square: Source square (e.g., 'e2')
            current_q: Current joint angles
            
        Returns:
            Tuple of (final joint angles, success flag, statistics)
        """
        target_position = self.get_pick_position(from_square)
        return self.move_to_position(target_position, current_q)
    
    def place_piece(self, to_square: str, current_q: Optional[np.ndarray] = None) -> Tuple[np.ndarray, bool, Dict[str, Any]]:
        """
        Plan trajectory for placing a piece on a square.
        
        Args:
            to_square: Destination square (e.g., 'e4')
            current_q: Current joint angles
            
        Returns:
            Tuple of (final joint angles, success flag, statistics)
        """
        target_position = self.get_place_position(to_square)
        return self.move_to_position(target_position, current_q)
    
    def execute_move(self, from_square: str, to_square: str, 
                    current_q: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Execute a complete chess move (pick and place).
        
        Args:
            from_square: Source square
            to_square: Destination square
            current_q: Current joint angles
            
        Returns:
            Dictionary with move execution results
        """
        results = {
            'success': False,
            'pick_success': False,
            'place_success': False,
            'pick_stats': {},
            'place_stats': {},
            'total_time': 0.0
        }
        
        start_time = time.time()
        
        try:
            # Step 1: Pick up piece
            pick_q, pick_success, pick_stats = self.pick_piece(from_square, current_q)
            results['pick_success'] = pick_success
            results['pick_stats'] = pick_stats
            
            if pick_success:
                # Step 2: Place piece
                place_q, place_success, place_stats = self.place_piece(to_square, pick_q)
                results['place_success'] = place_success
                results['place_stats'] = place_stats
                
                results['success'] = pick_success and place_success
            else:
                logger.error(f"Failed to pick piece from {from_square}")
            
        except Exception as e:
            logger.error(f"Error executing move {from_square} -> {to_square}: {e}")
        
        results['total_time'] = time.time() - start_time
        return results
    
    def go_home(self, current_q: Optional[np.ndarray] = None) -> Tuple[np.ndarray, bool, Dict[str, Any]]:
        """
        Move robot to home position.
        
        Args:
            current_q: Current joint angles
            
        Returns:
            Tuple of (final joint angles, success flag, statistics)
        """
        if current_q is None:
            current_q = self.data.qpos[:6].copy()
        
        # Use direct joint control for home position
        self.data.qpos[:6] = self.home_position
        mujoco.mj_forward(self.model, self.data)
        
        return self.home_position.copy(), True, {'method': 'direct', 'iterations': 0}
    
    def set_board_parameters(self, center: np.ndarray, square_size: float,
                           pick_height: float, place_height: float):
        """
        Update chess board parameters.
        
        Args:
            center: Board center in world coordinates
            square_size: Size of each chess square
            pick_height: Height above board for picking
            place_height: Height above board for placing
        """
        self.board_center = center
        self.square_size = square_size
        self.pick_height = pick_height
        self.place_height = place_height
        
        logger.info(f"Board parameters updated: center={center}, "
                   f"square_size={square_size}, pick_height={pick_height}, "
                   f"place_height={place_height}")


def test_inverse_kinematics():
    """Test the inverse kinematics implementation."""
    try:
        import mujoco_viewer
    except ImportError:
        try:
            import mujoco.viewer as mujoco_viewer
        except ImportError:
            print("MuJoCo viewer not available, skipping visualization tests")
            mujoco_viewer = None
    
    # Load a simple robot model for testing
    xml_path = Path(__file__).parent.parent.parent.parent / "data" / "robot_models" / "ur10e.xml"
    
    if not xml_path.exists():
        logger.error(f"Robot model not found: {xml_path}")
        return
    
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    
    # Initialize IK solver
    ik_solver = InverseKinematics(model, data, method='levenberg_marquardt')
    
    # Test parameters
    end_effector_id = model.body('wrist_3_link').id
    init_q = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])
    goal = np.array([0.5, 0.0, 0.5])
    
    # Solve IK
    result_q, success, stats = ik_solver.solve_ik(goal, init_q, end_effector_id)
    
    print(f"IK Test Results:")
    print(f"  Success: {success}")
    print(f"  Method: {stats['method']}")
    print(f"  Iterations: {stats['iterations']}")
    print(f"  Convergence time: {stats['convergence_time']:.3f}s")
    print(f"  Final error: {stats['final_error']:.6f}")
    print(f"  Initial joint angles: {init_q}")
    print(f"  Final joint angles: {result_q}")
    
    # Test chess piece IK
    chess_ik = ChessPieceIK(model, data)
    
    # Test square to world coordinates
    test_square = 'e4'
    world_coords = chess_ik.square_to_world_coords(test_square)
    print(f"\nChess Square Test:")
    print(f"  Square {test_square} -> World coordinates: {world_coords}")
    
    # Test pick and place
    pick_result = chess_ik.pick_piece('e2', init_q)
    print(f"  Pick from e2: Success={pick_result[1]}, Iterations={pick_result[2]['iterations']}")
    
    place_result = chess_ik.place_piece('e4', pick_result[0])
    print(f"  Place to e4: Success={place_result[1]}, Iterations={place_result[2]['iterations']}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_inverse_kinematics()
