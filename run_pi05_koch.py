#!/usr/bin/env python3
"""
Main execution script for running Pi-0.5 on Koch robot.
Integrates OpenPI model with LeRobot hardware control.
"""

import os
import sys
import json
import time
import logging
import argparse
from pathlib import Path
from datetime import datetime

# Add paths for imports
sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from openpi_lerobot_adapter import OpenPILeRobotAdapter
from koch_pi05_config import (
    KochPi05Config,
    get_default_config,
    get_simulation_config,
    get_high_precision_config,
    load_config_from_file
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_norm_stats(config: KochPi05Config):
    """Load normalization statistics from file if available."""
    if config.norm_stats_path and Path(config.norm_stats_path).exists():
        with open(config.norm_stats_path, 'r') as f:
            data = json.load(f)
            if 'norm_stats' in data:
                logger.info(f"Loaded normalization stats from {config.norm_stats_path}")
                return data['norm_stats']
    logger.warning("Using default normalization statistics")
    return None


def setup_environment(config: KochPi05Config):
    """Setup environment variables for optimal performance."""
    os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = str(config.memory_fraction)

    # Disable TF32 for more precise computations if needed
    if config.model_device == "cuda":
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    logger.info(f"Environment configured: Memory fraction={config.memory_fraction}, Device={config.model_device}")


def validate_hardware_connection(adapter: OpenPILeRobotAdapter):
    """Validate that hardware is properly connected."""
    try:
        # Test motor connection
        if adapter.bus:
            logger.info("Testing motor connection...")
            state = adapter._read_motor_state()
            logger.info(f"Motor state read successfully: {state}")

        # Test camera connection
        if adapter.cameras:
            logger.info("Testing camera connection...")
            images = adapter._capture_images()
            logger.info(f"Cameras working: follower={images['follower'].shape}, observer={images['observer'].shape}")

        return True
    except Exception as e:
        logger.error(f"Hardware validation failed: {e}")
        return False


def run_calibration_sequence(adapter: OpenPILeRobotAdapter):
    """Run a calibration sequence to verify motor ranges."""
    logger.info("Starting calibration sequence...")
    logger.info("Move the robot to a safe starting position and press Enter...")
    input()

    # Record home position
    home_position = adapter._read_motor_state()
    logger.info(f"Home position recorded: {home_position}")

    # Test each motor individually
    motor_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

    for i, name in enumerate(motor_names):
        logger.info(f"\nTesting {name} (motor {i})...")

        # Move slightly positive
        test_action = home_position.copy()
        test_action[i] += 10 if i < 5 else 0.2  # Small movement
        adapter.send_action(test_action)
        time.sleep(1)

        # Return to home
        adapter.send_action(home_position)
        time.sleep(1)

        # Move slightly negative
        test_action = home_position.copy()
        test_action[i] -= 10 if i < 5 else 0.2  # Small movement
        adapter.send_action(test_action)
        time.sleep(1)

        # Return to home
        adapter.send_action(home_position)
        time.sleep(1)

    logger.info("Calibration sequence complete!")


def run_demo_sequence(adapter: OpenPILeRobotAdapter):
    """Run a demonstration sequence to show capabilities."""
    logger.info("Starting demonstration sequence...")

    # Simple pick and place demonstration
    demo_positions = [
        # Starting position
        [0, -10, 20, -70, -60, 0.0],
        # Move to object
        [30, -20, 40, -70, -60, 0.0],
        # Lower to grasp
        [30, -30, 50, -70, -60, 0.0],
        # Close gripper
        [30, -30, 50, -70, -60, 1.0],
        # Lift object
        [30, -20, 40, -70, -60, 1.0],
        # Move to target
        [-30, -20, 40, -70, -60, 1.0],
        # Lower to place
        [-30, -30, 50, -70, -60, 1.0],
        # Open gripper
        [-30, -30, 50, -70, -60, 0.0],
        # Return home
        [0, -10, 20, -70, -60, 0.0],
    ]

    for i, pos in enumerate(demo_positions):
        logger.info(f"Demo step {i+1}/{len(demo_positions)}")
        adapter.send_action(pos)
        time.sleep(2)

    logger.info("Demonstration complete!")


def main():
    parser = argparse.ArgumentParser(
        description="Run Pi-0.5 model on Koch robot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default configuration
  python run_pi05_koch.py

  # Run in simulation mode (no hardware)
  python run_pi05_koch.py --simulation

  # Run with custom configuration file
  python run_pi05_koch.py --config my_config.json

  # Run calibration sequence
  python run_pi05_koch.py --calibrate

  # Run for specific number of steps
  python run_pi05_koch.py --max-steps 1000

  # Run with rerun visualization
  python run_pi05_koch.py --display-data
        """
    )

    # Configuration options
    parser.add_argument('--config', type=str, help='Path to configuration file')
    parser.add_argument('--simulation', action='store_true', help='Run in simulation mode without hardware')
    parser.add_argument('--high-precision', action='store_true', help='Use high precision control settings')

    # Model options
    parser.add_argument('--checkpoint', type=str, help='Path to model checkpoint')
    parser.add_argument('--device', choices=['cuda', 'cpu'], help='Device for inference')

    # Hardware options
    parser.add_argument('--port', type=str, help='Serial port for motors')
    parser.add_argument('--camera-ids', nargs=2, type=int, help='Camera IDs (follower, observer)')

    # Control options
    parser.add_argument('--control-rate', type=int, help='Control loop rate in Hz')
    parser.add_argument('--max-steps', type=int, help='Maximum number of control steps')

    # Actions
    parser.add_argument('--calibrate', action='store_true', help='Run calibration sequence')
    parser.add_argument('--demo', action='store_true', help='Run demonstration sequence')
    parser.add_argument('--validate', action='store_true', help='Only validate hardware connection')

    # Logging
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    parser.add_argument('--log-file', type=str, help='Save logs to file')

    # Visualization
    parser.add_argument('--display-data', action='store_true', help='Enable rerun visualization')

    args = parser.parse_args()

    # Setup logging
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.log_file:
        file_handler = logging.FileHandler(args.log_file)
        file_handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        ))
        logging.getLogger().addHandler(file_handler)

    # Load configuration
    if args.config:
        logger.info(f"Loading configuration from {args.config}")
        config = load_config_from_file(args.config)
    elif args.simulation:
        logger.info("Using simulation configuration")
        config = get_simulation_config()
    elif args.high_precision:
        logger.info("Using high precision configuration")
        config = get_high_precision_config()
    else:
        logger.info("Using default configuration")
        config = get_default_config()

    # Override configuration with command line arguments
    if args.checkpoint:
        config.checkpoint_path = args.checkpoint
    if args.device:
        config.model_device = args.device
    if args.port:
        config.motor_port = args.port
    if args.control_rate:
        config.control_rate = args.control_rate
    if args.camera_ids:
        config.cameras['follower'].id = args.camera_ids[0]
        config.cameras['observer'].id = args.camera_ids[1]

    # Setup environment
    setup_environment(config)

    # Load normalization statistics
    norm_stats = load_norm_stats(config)

    # Create adapter
    logger.info("Initializing OpenPI-LeRobot adapter...")
    adapter = OpenPILeRobotAdapter(
        checkpoint_path=config.checkpoint_path,
        norm_stats=norm_stats,
        camera_configs=config.cameras if not args.simulation else None,
        motor_port=config.motor_port,
        control_rate=config.control_rate,
        use_degrees=True,
        device=config.model_device,
        display_data=args.display_data
    )

    # Connect to hardware
    logger.info("Connecting to hardware...")
    adapter.connect()

    # Validate connection if requested
    if args.validate:
        success = validate_hardware_connection(adapter)
        sys.exit(0 if success else 1)

    # Run calibration if requested
    if args.calibrate:
        run_calibration_sequence(adapter)
        if not args.demo:  # Exit if only calibration was requested
            adapter.disconnect()
            sys.exit(0)

    # Run demo if requested
    if args.demo:
        run_demo_sequence(adapter)
        adapter.disconnect()
        sys.exit(0)

    # Run main control loop
    logger.info("=" * 60)
    logger.info("Starting Pi-0.5 control on Koch robot")
    logger.info(f"Control rate: {config.control_rate} Hz")
    logger.info(f"Inference rate: {config.inference_rate} Hz")
    logger.info(f"Action horizon: {config.action_horizon} steps")
    logger.info("Press Ctrl+C to stop")
    logger.info("=" * 60)

    try:
        start_time = datetime.now()
        adapter.run_control_loop(max_steps=args.max_steps)
        elapsed_time = datetime.now() - start_time
        logger.info(f"Control loop ran for {elapsed_time}")
    except KeyboardInterrupt:
        logger.info("\nShutting down gracefully...")
    except Exception as e:
        logger.error(f"Error in control loop: {e}", exc_info=True)
    finally:
        adapter.disconnect()
        logger.info("Cleanup complete")


if __name__ == "__main__":
    main()