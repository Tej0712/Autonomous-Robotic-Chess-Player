import mujoco
import mujoco_viewer
import numpy as np
import time
from pathlib import Path
from typing import List, Tuple, Optional
import logging

class ChessRobotEnv:
    
    def __init__(self, model_path: Optional[str] = None, use_viewer: bool = True):
        self.logger = logging.getLogger(__name__)
        logging.basicConfig(level=logging.INFO)
        
        if model_path is None:
            project_root = Path(__file__).parent.parent.parent
            self.model_path = project_root / "data" / "robot_models" / "ur10e.xml"
        else:
            self.model_path = Path(model_path)
            
        if not self.model_path.exists():
            raise FileNotFoundError(f"Robot model not found: {self.model_path}")
        
        self.model = None
        self.data = None
        self.viewer = None
        self.use_viewer = use_viewer
        
        self.home_position = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])
        self.current_position = self.home_position.copy()
        
        self.setup_simulation()
        
    def setup_simulation(self):
        try:
            self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
            self.data = mujoco.MjData(self.model)
            
            self.reset_robot()
            
            self.logger.info(f"Chess robot environment loaded successfully")
            self.logger.info(f"Robot has {self.model.nq} joints")
            
            joint_names = [self.model.joint(i).name for i in range(self.model.njnt)]
            self.logger.info(f"Joint names: {joint_names}")
            
        except Exception as e:
            self.logger.error(f"Failed to setup simulation: {e}")
            raise
    
    def reset_robot(self):
        if self.model.nq >= 6:
            self.data.qpos[:6] = self.home_position
            self.current_position = self.home_position.copy()
        
        mujoco.mj_forward(self.model, self.data)
        self.logger.info("Robot reset to home position")
    
    def get_joint_positions(self) -> np.ndarray:
        return self.data.qpos[:6].copy()
    
    def set_joint_positions(self, positions: np.ndarray):
        if len(positions) >= 6:
            self.data.qpos[:6] = positions[:6]
            self.current_position = positions[:6].copy()
            mujoco.mj_forward(self.model, self.data)
    
    def get_end_effector_position(self) -> np.ndarray:
        try:
            for i in range(self.model.nbody):
                body_name = self.model.body(i).name
                if 'wrist_3' in body_name or 'end' in body_name.lower():
                    return self.data.xpos[i].copy()
            
            return self.data.xpos[-1].copy()
        except:
            return np.array([0.0, 0.0, 0.0])
    
    def start_viewer(self):
        if self.use_viewer and self.viewer is None:
            self.viewer = mujoco_viewer.MujocoViewer(self.model, self.data)
            self.logger.info("Viewer started")
    
    def update_viewer(self):
        if self.viewer is not None:
            self.viewer.render()
    
    def close_viewer(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
            self.logger.info("Viewer closed")
    
    def step_simulation(self, steps: int = 1):
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)
    
    def smooth_move_to_position(self, target_position: np.ndarray, duration: float = 2.0):
        if len(target_position) < 6:
            self.logger.error(f"Target position must have 6 joints, got {len(target_position)}")
            return False
        
        start_pos = self.current_position.copy()
        target_pos = target_position[:6]
        
        steps = int(duration * 100)
        
        self.logger.info(f"Moving from {start_pos} to {target_pos} in {duration}s")
        
        for i in range(steps + 1):
            t = i / steps
            t_smooth = 0.5 * (1 - np.cos(np.pi * t))
            
            current_pos = start_pos + t_smooth * (target_pos - start_pos)
            self.set_joint_positions(current_pos)
            
            self.step_simulation()
            if self.viewer:
                self.update_viewer()
                time.sleep(0.01)
        
        self.logger.info("Move completed")
        return True
    
    def chess_pick_and_place(self, from_square: str, to_square: str):
        self.logger.info(f"Chess move: {from_square} -> {to_square}")
        
        positions = [
            self.home_position,
            np.array([0.3, -1.2, 1.2, -1.5, -1.5, 0.0]),
            np.array([0.3, -1.0, 1.0, -1.3, -1.5, 0.0]),
            np.array([0.3, -1.2, 1.2, -1.5, -1.5, 0.0]),
            np.array([-0.3, -1.2, 1.2, -1.5, -1.5, 0.0]),
            np.array([-0.3, -1.0, 1.0, -1.3, -1.5, 0.0]),
            np.array([-0.3, -1.2, 1.2, -1.5, -1.5, 0.0]),
            self.home_position
        ]
        
        move_names = ["Home", "Above Source", "Pick", "Lift", "Above Target", "Place", "Lift", "Home"]
        
        for i, (pos, name) in enumerate(zip(positions, move_names)):
            self.logger.info(f"Step {i+1}: {name}")
            self.smooth_move_to_position(pos, duration=1.5)
            time.sleep(0.5)
        
        self.logger.info("Chess move simulation completed")
    
    def demo_sequence(self):
        self.logger.info("Starting demo sequence...")
        
        if self.use_viewer:
            self.start_viewer()
        
        demo_moves = [
            ("e2", "e4"),
            ("d7", "d5"), 
            ("Ng1", "f3"),
            ("Bc8", "g4")
        ]
        
        for from_sq, to_sq in demo_moves:
            self.chess_pick_and_place(from_sq, to_sq)
            time.sleep(1.0)
        
        self.logger.info("Demo sequence completed")

if __name__ == "__main__":
    print("Testing complete chess robot environment...")
    
    try:
        env = ChessRobotEnv(use_viewer=True)
        print("Chess robot environment created!")
        
        joint_pos = env.get_joint_positions()
        print(f"Current joint positions: {joint_pos}")
        
        end_pos = env.get_end_effector_position()
        print(f"End effector position: {end_pos}")
        
        print("Starting chess robot demo...")
        print("You should see the robot performing chess moves!")
        
        env.demo_sequence()
        
        print("Demo completed successfully!")
        
        if env.viewer:
            print("Press Enter to close...")
            input()
            env.close_viewer()
        
    except Exception as e:
        print(f"Error: {e}")