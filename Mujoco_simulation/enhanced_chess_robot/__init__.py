"""
Enhanced Chess Robot Simulation System

This module provides a sophisticated MuJoCo-based chess robot simulation
with advanced movement sequences, waypoint management, and chess-specific
operations like castling, en passant, and captures.
"""

from .enhanced_chess_robot import EnhancedChessRobot
from .waypoint_system import WaypointSystem
from .movement_orchestrator import MovementOrchestrator
from .chess_movement_controller import ChessMovementController

__all__ = [
    'EnhancedChessRobot',
    'WaypointSystem', 
    'MovementOrchestrator',
    'ChessMovementController'
]
