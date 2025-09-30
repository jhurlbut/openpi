#!/usr/bin/env python3
"""
OpenPI-LeRobot Adapter
Bridges OpenPI's JAX-based Pi-0.5 model with LeRobot's robot control infrastructure.
"""

import os
import time
import numpy as np
import cv2
from collections import deque
from pathlib import Path
import logging

# Set memory fraction before importing JAX
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.8'

# OpenPI imports
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config

# Import visualization utilities if available
try:
    from visualization_openpi import (
        init_rerun_openpi,
        log_openpi_data,
        log_action_horizon,
        log_performance_metrics,
        shutdown_rerun,
        MOTOR_NAMES
    )
    RERUN_AVAILABLE = True
except ImportError:
    RERUN_AVAILABLE = False
    logging.info("Rerun visualization not available")

# LeRobot imports - these will be available when running with LeRobot
try:
    from lerobot.cameras.utils import make_cameras_from_configs
    from lerobot.motors import Motor, MotorCalibration, MotorNormMode
    from lerobot.motors.dynamixel import DynamixelMotorsBus, OperatingMode
    from lerobot.robots.robot import Robot
    from lerobot.robots.utils import ensure_safe_goal_position
    LEROBOT_AVAILABLE = True
except ImportError:
    LEROBOT_AVAILABLE = False
    logging.warning("LeRobot not available. Motor control will be simulated.")

# ============================================================================
# NORMALIZATION STATISTICS
# ============================================================================

DEFAULT_NORM_STATS = {
    "state": {
        "mean": np.array([21.235, -6.226, 30.901, -75.667, -62.329, 38.748]),
        "std": np.array([16.480, 31.779, 37.386, 16.958, 19.555, 11.004])
    },
    "actions": {
        "mean": np.array([21.490, -7.433, 34.413, -75.811, -62.125, 27.614]),
        "std": np.array([16.556, 31.209, 37.515, 18.204, 19.745, 39.474])
    }
}

# ============================================================================
# OPENPI-LEROBOT ADAPTER
# ============================================================================

class OpenPILeRobotAdapter:
    """Adapter to use OpenPI models with LeRobot's robot control infrastructure."""

    def __init__(
        self,
        checkpoint_path: str,
        norm_stats: dict = None,
        camera_configs: dict = None,
        motor_port: str = "/dev/ttyUSB0",
        control_rate: int = 15,
        use_degrees: bool = True,
        device: str = "cuda",
        display_data: bool = False
    ):
        """Initialize the adapter.

        Args:
            checkpoint_path: Path to fine-tuned OpenPI checkpoint
            norm_stats: Normalization statistics dictionary
            camera_configs: LeRobot camera configurations
            motor_port: Serial port for motor communication
            control_rate: Control loop frequency in Hz
            use_degrees: Whether to use degrees for motor positions
            device: Device for inference ('cuda' or 'cpu')
            display_data: Whether to enable rerun visualization
        """
        self.checkpoint_path = checkpoint_path
        self.norm_stats = norm_stats or DEFAULT_NORM_STATS
        self.control_rate = control_rate
        self.dt = 1.0 / control_rate
        self.device = device
        self.display_data = display_data

        # Initialize OpenPI model
        self._init_openpi_model()

        # Initialize LeRobot components if available
        if LEROBOT_AVAILABLE:
            self._init_lerobot_components(motor_port, use_degrees, camera_configs)
        else:
            self._init_dummy_components()

        # Action buffering
        self.action_buffer = deque(maxlen=15)
        self.last_inference_time = 0
        self.inference_interval = 0.5  # Run inference every 0.5 seconds

        # Servo limits (degrees)
        self.servo_limits = {
            0: (-90, 90),     # shoulder_pan
            1: (-45, 45),     # shoulder_lift
            2: (-60, 60),     # elbow_flex
            3: (-180, 180),   # wrist_flex
            4: (-90, 90),     # wrist_roll
            5: (0, 1),        # gripper (normalized 0-1)
        }

        # Initialize rerun if requested
        if self.display_data and RERUN_AVAILABLE:
            init_rerun_openpi("openpi_control", spawn_viewer=True)
            logging.info("Rerun visualization initialized")

        # Track timing for visualization
        self.frame_index = 0
        self.start_time = time.time()

        logging.info("OpenPI-LeRobot Adapter initialized")

    def _init_openpi_model(self):
        """Initialize the OpenPI model."""
        logging.info(f"Loading OpenPI model from {self.checkpoint_path}")

        # Load configuration
        config = _config.get_config("pi05_square_peg_lora")

        # Create policy
        self.policy = _policy_config.create_trained_policy(
            config,
            self.checkpoint_path,
            default_prompt="Place the block onto the two pegs."
        )

        logging.info("OpenPI model loaded successfully")

    def _init_lerobot_components(self, motor_port, use_degrees, camera_configs):
        """Initialize LeRobot motors and cameras."""
        # Initialize motor bus
        norm_mode_body = MotorNormMode.DEGREES if use_degrees else MotorNormMode.RANGE_M100_100

        self.bus = DynamixelMotorsBus(
            port=motor_port,
            motors={
                "shoulder_pan": Motor(1, "xl430-w250", norm_mode_body),
                "shoulder_lift": Motor(2, "xl430-w250", norm_mode_body),
                "elbow_flex": Motor(3, "xl330-m288", norm_mode_body),
                "wrist_flex": Motor(4, "xl330-m288", norm_mode_body),
                "wrist_roll": Motor(5, "xl330-m288", norm_mode_body),
                "gripper": Motor(6, "xl330-m288", MotorNormMode.RANGE_0_100),
            }
        )

        # Initialize cameras if configs provided
        if camera_configs:
            self.cameras = make_cameras_from_configs(camera_configs)
        else:
            self.cameras = self._init_opencv_cameras()

        self.use_lerobot = True

    def _init_opencv_cameras(self):
        """Initialize cameras using OpenCV as fallback."""
        cameras = {}
        try:
            cameras['follower'] = cv2.VideoCapture(0)
            cameras['observer'] = cv2.VideoCapture(1)

            for cam in cameras.values():
                cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            logging.info("OpenCV cameras initialized")
        except Exception as e:
            logging.warning(f"Camera initialization failed: {e}")
            cameras = None

        return cameras

    def _init_dummy_components(self):
        """Initialize dummy components for testing without hardware."""
        self.bus = None
        self.cameras = None
        self.use_lerobot = False
        self.dummy_state = np.array([0, -10, 20, -70, -60, 0.5])
        logging.warning("Using dummy components - no hardware control")

    def connect(self):
        """Connect to robot hardware."""
        if self.use_lerobot and self.bus:
            self.bus.connect()
            self.configure_motors()
            logging.info("Connected to robot hardware")
        else:
            logging.info("Running in simulation mode")

    def configure_motors(self):
        """Configure motor settings."""
        if not self.bus:
            return

        with self.bus.torque_disabled():
            self.bus.configure_motors()

            # Set operating modes
            for motor in self.bus.motors:
                if motor != "gripper":
                    self.bus.write("Operating_Mode", motor, OperatingMode.EXTENDED_POSITION.value)
                else:
                    self.bus.write("Operating_Mode", motor, OperatingMode.CURRENT_POSITION.value)

            # Set PID gains for better tracking
            self.bus.write("Position_P_Gain", "elbow_flex", 1500)
            self.bus.write("Position_I_Gain", "elbow_flex", 0)
            self.bus.write("Position_D_Gain", "elbow_flex", 600)

    def get_observation(self):
        """Get current observation from cameras and motors."""
        # Capture images
        images = self._capture_images()

        # Read motor state
        state = self._read_motor_state()

        # Format for OpenPI model
        observation = {
            "observation.images.follower_cam": images['follower'],
            "observation.images.observer_cam": images['observer'],
            "observation.state": state,
            "task": "Place the block onto the two pegs.",
        }

        return observation, state

    def _capture_images(self):
        """Capture images from cameras."""
        if self.cameras is None:
            # Return dummy images
            return {
                'follower': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
                'observer': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            }

        if self.use_lerobot:
            # Use LeRobot camera interface
            follower_img = self.cameras['follower'].async_read()
            observer_img = self.cameras['observer'].async_read()
        else:
            # Use OpenCV
            ret1, follower_img = self.cameras['follower'].read()
            ret2, observer_img = self.cameras['observer'].read()

            if not (ret1 and ret2):
                raise RuntimeError("Failed to capture from cameras")

            # Convert BGR to RGB
            follower_img = cv2.cvtColor(follower_img, cv2.COLOR_BGR2RGB)
            observer_img = cv2.cvtColor(observer_img, cv2.COLOR_BGR2RGB)

        return {'follower': follower_img, 'observer': observer_img}

    def _read_motor_state(self):
        """Read current motor positions."""
        if self.bus is None:
            return self.dummy_state

        if self.use_lerobot:
            # Read from LeRobot motor bus
            positions = self.bus.sync_read("Present_Position")
            state = np.array([
                positions["shoulder_pan"],
                positions["shoulder_lift"],
                positions["elbow_flex"],
                positions["wrist_flex"],
                positions["wrist_roll"],
                positions["gripper"] / 100.0  # Normalize gripper to 0-1
            ])
        else:
            state = self.dummy_state

        return state.astype(np.float32)

    def predict_actions(self, observation):
        """Get action predictions from OpenPI model."""
        # Run inference
        output = self.policy.infer(observation)
        actions = output.get("actions", output.get("action", None))

        if actions is None:
            raise ValueError("No actions in model output")

        # Extract 6 DOF actions
        actions_6d = actions[:, :6]  # Shape: (15, 6)

        # Check if actions are already denormalized (typical range check)
        # If actions are mostly in [-1, 1], they need denormalization
        if np.abs(actions_6d).max() < 10:  # Likely normalized
            # Apply denormalization
            mean = np.array(self.norm_stats["actions"]["mean"])
            std = np.array(self.norm_stats["actions"]["std"])
            denormalized = actions_6d * std + mean
        else:
            # Actions appear to be already in degrees/real values
            denormalized = actions_6d

        # Apply safety clipping based on servo limits
        clipped = np.zeros_like(denormalized)
        for i in range(6):
            min_val, max_val = self.servo_limits[i]
            if i == 5:  # Gripper is normalized 0-1
                clipped[:, i] = np.clip(denormalized[:, i] / 100.0, 0, 1)
            else:
                clipped[:, i] = np.clip(denormalized[:, i], min_val, max_val)

        return clipped

    def send_action(self, action):
        """Send action to motors."""
        if self.bus is None:
            # Simulate action execution
            self.dummy_state = action
            logging.debug(f"Dummy action: {action}")
            return

        if self.use_lerobot:
            # Convert to LeRobot action format
            goal_pos = {
                "shoulder_pan": action[0],
                "shoulder_lift": action[1],
                "elbow_flex": action[2],
                "wrist_flex": action[3],
                "wrist_roll": action[4],
                "gripper": action[5] * 100  # Convert to 0-100 range
            }

            # Apply safety limits if configured
            if hasattr(self, 'max_relative_target'):
                present_pos = self.bus.sync_read("Present_Position")
                goal_present_pos = {key: (g_pos, present_pos[key]) for key, g_pos in goal_pos.items()}
                goal_pos = ensure_safe_goal_position(goal_present_pos, self.max_relative_target)

            # Send to motors
            self.bus.sync_write("Goal_Position", goal_pos)

    def run_control_loop(self, max_steps=None):
        """Run the main control loop."""
        logging.info("Starting control loop")
        logging.info("Press Ctrl+C to stop")

        step = 0
        try:
            while max_steps is None or step < max_steps:
                loop_start = time.time()

                # Get observation
                observation, current_state = self.get_observation()

                # Track whether we got new predictions
                new_predictions = None
                inference_time = None

                # Run inference when needed
                current_time = time.time()
                if (len(self.action_buffer) == 0 or
                    current_time - self.last_inference_time > self.inference_interval):

                    # Measure inference time
                    inference_start = time.time()

                    # Get new action predictions
                    actions = self.predict_actions(observation)
                    new_predictions = actions.copy()

                    inference_time = time.time() - inference_start

                    # Add to buffer
                    self.action_buffer.extend(actions)
                    self.last_inference_time = current_time

                    logging.info(f"Step {step}: New actions predicted, buffer size: {len(self.action_buffer)}")

                # Execute next action
                current_action = None
                if len(self.action_buffer) > 0:
                    current_action = self.action_buffer.popleft()
                    self.send_action(current_action)

                # Calculate elapsed time for this loop
                elapsed = time.time() - loop_start

                # Log to rerun if enabled
                if self.display_data and RERUN_AVAILABLE:
                    self.frame_index += 1
                    timestamp = time.time() - self.start_time

                    # Prepare metrics
                    metrics = {
                        'control_dt': elapsed,
                        'buffer_size': len(self.action_buffer),
                        'fps_target': self.control_rate
                    }
                    if inference_time is not None:
                        metrics['inference_time'] = inference_time
                    if elapsed > 0:
                        metrics['fps_actual'] = 1.0 / elapsed

                    # Log all data
                    log_openpi_data(
                        observation=observation,
                        state=current_state,
                        action=current_action,
                        predictions=new_predictions,
                        metrics=metrics,
                        frame_index=self.frame_index,
                        timestamp=timestamp
                    )

                # Maintain control rate
                if elapsed < self.dt:
                    time.sleep(self.dt - elapsed)

                step += 1

        except KeyboardInterrupt:
            logging.info("\nControl loop interrupted")
        finally:
            self.disconnect()

    def disconnect(self):
        """Disconnect from hardware."""
        if self.bus and self.use_lerobot:
            self.bus.disconnect(disable_torque=True)
            logging.info("Disconnected from robot")

        if self.cameras and not self.use_lerobot:
            for cam in self.cameras.values():
                cam.release()
            logging.info("Cameras released")

        # Shutdown rerun if it was used
        if self.display_data and RERUN_AVAILABLE:
            shutdown_rerun()
            logging.info("Rerun visualization shutdown")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="OpenPI-LeRobot Adapter")
    parser.add_argument('--checkpoint', type=str,
                       default="/media/james/CRUCIALMX500/pi005/openpi/checkpoints/pi05_square_peg_lora/square_peg_lora_finetune/9999",
                       help="Path to OpenPI checkpoint")
    parser.add_argument('--port', type=str, default="/dev/ttyUSB0",
                       help="Motor serial port")
    parser.add_argument('--max-steps', type=int, help="Maximum control steps")
    parser.add_argument('--test', action='store_true', help="Run in test mode without hardware")
    parser.add_argument('--display-data', action='store_true',
                       help="Enable rerun visualization")

    args = parser.parse_args()

    # Initialize adapter
    adapter = OpenPILeRobotAdapter(
        checkpoint_path=args.checkpoint,
        motor_port=args.port if not args.test else None
    )

    # Connect to hardware
    adapter.connect()

    # Run control loop
    adapter.run_control_loop(max_steps=args.max_steps)