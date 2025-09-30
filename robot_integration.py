#!/usr/bin/env python3
"""
Quick-start implementation for robot integration with fine-tuned Pi-0.5 model.
Based on the comprehensive ROBOT_INTEGRATION_GUIDE.md

Usage:
    1. Implement your ServoControllerInterface
    2. Run: python robot_integration.py
"""

import os
import time
import numpy as np
import cv2
from collections import deque
from abc import ABC, abstractmethod

# Set memory fraction before importing JAX
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.8'

from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config

# ============================================================================
# NORMALIZATION STATISTICS FROM YOUR DATASET
# ============================================================================

NORM_STATS = {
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
# SERVO CONTROLLER INTERFACE (You need to implement this)
# ============================================================================

class ServoControllerInterface(ABC):
    """Abstract interface for your servo controller.

    Implement this class with your specific hardware API.
    """

    @abstractmethod
    def get_servo_angle(self, servo_id: int) -> float:
        """Get current angle of servo in degrees."""
        pass

    @abstractmethod
    def set_servo_angle(self, servo_id: int, angle: float):
        """Set servo to specified angle in degrees."""
        pass

    @abstractmethod
    def get_gripper_position(self) -> float:
        """Get gripper position (0=open, 1=closed)."""
        pass

    @abstractmethod
    def set_gripper(self, position: float):
        """Set gripper position (0=open, 1=closed)."""
        pass

# ============================================================================
# EXAMPLE SERVO CONTROLLER (Replace with your implementation)
# ============================================================================

class DummyServoController(ServoControllerInterface):
    """Dummy implementation for testing without hardware."""

    def __init__(self):
        self.positions = np.array([0, -10, 20, -70, -60, 0.5])
        print("WARNING: Using dummy servo controller - implement real controller!")

    def get_servo_angle(self, servo_id: int) -> float:
        return self.positions[servo_id]

    def set_servo_angle(self, servo_id: int, angle: float):
        self.positions[servo_id] = angle
        print(f"[DUMMY] Servo {servo_id} -> {angle:.1f}°")

    def get_gripper_position(self) -> float:
        return self.positions[5]

    def set_gripper(self, position: float):
        self.positions[5] = position
        print(f"[DUMMY] Gripper -> {position:.2f}")

# ============================================================================
# MAIN ROBOT CONTROLLER
# ============================================================================

class SquarePegRobot:
    """Complete robot controller for square peg task."""

    def __init__(self, servo_controller, camera_ids=(0, 1), checkpoint_path=None):
        """Initialize robot system.

        Args:
            servo_controller: Implementation of ServoControllerInterface
            camera_ids: Tuple of (follower_cam_id, observer_cam_id)
            checkpoint_path: Path to fine-tuned model checkpoint
        """
        print("Initializing Square Peg Robot...")

        # Hardware interfaces
        self.servo_controller = servo_controller
        self.init_cameras(camera_ids)

        # Model
        if checkpoint_path is None:
            checkpoint_path = "/media/james/CRUCIALMX500/pi005/openpi/checkpoints/pi05_square_peg_lora/square_peg_lora_finetune/9999"
        self.init_model(checkpoint_path)

        # Control parameters
        self.control_rate = 15  # Hz
        self.dt = 1.0 / self.control_rate
        self.action_buffer = deque(maxlen=15)

        # Servo limits
        self.servo_limits = {
            0: (-90, 90),     # Base
            1: (-45, 45),     # Shoulder
            2: (-60, 60),     # Elbow
            3: (-180, 180),   # Wrist roll
            4: (-90, 90),     # Wrist pitch
            5: (0, 1),        # Gripper
        }

        print("Robot initialized successfully!")

    def init_cameras(self, camera_ids):
        """Initialize cameras."""
        try:
            self.follower_cam = cv2.VideoCapture(camera_ids[0])
            self.observer_cam = cv2.VideoCapture(camera_ids[1])

            for cam in [self.follower_cam, self.observer_cam]:
                cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            print(f"Cameras initialized: {camera_ids}")
        except Exception as e:
            print(f"WARNING: Camera init failed: {e}")
            print("Using dummy camera data")
            self.follower_cam = None
            self.observer_cam = None

    def init_model(self, checkpoint_path):
        """Load fine-tuned model."""
        print(f"Loading model from {checkpoint_path}")
        config = _config.get_config("pi05_square_peg_lora")

        self.policy = _policy_config.create_trained_policy(
            config,
            checkpoint_path,
            default_prompt="Place the block onto the two pegs."
        )
        print("Model loaded successfully!")

    def capture_images(self):
        """Capture images from cameras."""
        if self.follower_cam is None:
            # Return dummy images for testing
            return {
                'follower': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
                'observer': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            }

        ret1, follower_img = self.follower_cam.read()
        ret2, observer_img = self.observer_cam.read()

        if not (ret1 and ret2):
            raise RuntimeError("Failed to capture from cameras")

        # Convert BGR to RGB
        follower_img = cv2.cvtColor(follower_img, cv2.COLOR_BGR2RGB)
        observer_img = cv2.cvtColor(observer_img, cv2.COLOR_BGR2RGB)

        return {'follower': follower_img, 'observer': observer_img}

    def read_servo_state(self):
        """Read current servo positions."""
        state = np.zeros(6, dtype=np.float32)

        for i in range(6):
            if i == 5:  # Gripper
                state[i] = self.servo_controller.get_gripper_position()
            else:
                state[i] = self.servo_controller.get_servo_angle(i)

        return state

    def get_observation(self):
        """Get complete observation for model."""
        images = self.capture_images()
        state = self.read_servo_state()

        # Format for model
        observation = {
            "observation.images.follower_cam": images['follower'],
            "observation.images.observer_cam": images['observer'],
            "observation.state": state,
            "task": "Place the block onto the two pegs.",
        }

        return observation, state

    def predict_actions(self, observation):
        """Get actions from model."""
        output = self.policy.infer(observation)
        actions = output.get("actions", output.get("action", None))

        if actions is None:
            raise ValueError("No actions in model output")

        # Extract relevant dimensions and denormalize
        actions_6d = actions[:, :6]  # Shape: (15, 6)
        denormalized = actions_6d * NORM_STATS["actions"]["std"] + NORM_STATS["actions"]["mean"]

        return denormalized

    def actions_to_commands(self, actions, current_state, max_delta=5):
        """Convert actions to safe servo commands."""
        commands = []
        prev_state = current_state.copy()

        for action in actions:
            cmd = {}
            for i in range(6):
                # Get target position
                if i == 5:  # Gripper
                    target = np.clip(action[i], 0, 1)
                    max_d = 0.2
                else:
                    min_val, max_val = self.servo_limits[i]
                    target = np.clip(action[i], min_val, max_val)
                    max_d = max_delta

                # Apply safety limit
                current = prev_state[i]
                delta = np.clip(target - current, -max_d, max_d)
                cmd[f'servo_{i}'] = current + delta
                prev_state[i] = cmd[f'servo_{i}']

            commands.append(cmd)

        return commands

    def execute_command(self, command):
        """Execute servo command."""
        for i in range(6):
            value = command[f'servo_{i}']
            if i == 5:  # Gripper
                self.servo_controller.set_gripper(value)
            else:
                self.servo_controller.set_servo_angle(i, value)

    def run(self, max_steps=None):
        """Main control loop."""
        print("\n" + "="*50)
        print("Starting Square Peg Task")
        print("="*50)
        print("Press Ctrl+C to stop\n")

        step = 0
        last_inference_time = 0
        inference_interval = 0.5  # seconds

        try:
            while max_steps is None or step < max_steps:
                loop_start = time.time()

                # Get observation
                observation, current_state = self.get_observation()

                # Run inference when needed
                current_time = time.time()
                if (len(self.action_buffer) == 0 or
                    current_time - last_inference_time > inference_interval):

                    # Get new actions
                    actions = self.predict_actions(observation)

                    # Convert to safe commands
                    commands = self.actions_to_commands(actions, current_state)

                    # Add to buffer
                    self.action_buffer.extend(commands)
                    last_inference_time = current_time

                    print(f"[Step {step}] New actions predicted, buffer size: {len(self.action_buffer)}")

                # Execute next action
                if len(self.action_buffer) > 0:
                    next_command = self.action_buffer.popleft()
                    self.execute_command(next_command)

                # Maintain control rate
                elapsed = time.time() - loop_start
                if elapsed < self.dt:
                    time.sleep(self.dt - elapsed)

                step += 1

        except KeyboardInterrupt:
            print("\n\nStopping robot...")
        finally:
            self.emergency_stop()

    def emergency_stop(self):
        """Emergency stop - hold current position."""
        current = self.read_servo_state()
        print(f"Emergency stop at position: {current}")

        for i in range(6):
            if i == 5:
                self.servo_controller.set_gripper(current[i])
            else:
                self.servo_controller.set_servo_angle(i, current[i])

        print("Robot stopped safely")

# ============================================================================
# TEST FUNCTIONS
# ============================================================================

def test_inference():
    """Test model inference without hardware."""
    print("\n" + "="*50)
    print("Testing Model Inference")
    print("="*50)

    # Create dummy controller
    controller = DummyServoController()
    robot = SquarePegRobot(controller)

    # Get observation
    obs, state = robot.get_observation()
    print(f"Current state: {state}")

    # Run inference
    import time
    start = time.time()
    actions = robot.predict_actions(obs)
    inference_time = time.time() - start

    print(f"Inference time: {inference_time*1000:.1f}ms")
    print(f"Actions shape: {actions.shape}")
    print(f"First action: {actions[0]}")

    # Test command generation
    commands = robot.actions_to_commands(actions, state)
    print(f"First command: {commands[0]}")

    print("\n✓ Inference test passed!")

def test_components():
    """Test individual components."""
    print("\n" + "="*50)
    print("Component Tests")
    print("="*50)

    # Test servo limits
    controller = DummyServoController()
    robot = SquarePegRobot(controller)

    # Test extreme values
    extreme = np.array([[200, -200, 300, -400, 200, 2]])
    commands = robot.actions_to_commands(extreme, np.zeros(6))

    cmd = commands[0]
    print("Testing safety limits on extreme values:")
    for i in range(6):
        print(f"  Servo {i}: {cmd[f'servo_{i}']:.1f}")

    assert -90 <= cmd['servo_0'] <= 90
    assert -45 <= cmd['servo_1'] <= 45
    assert -60 <= cmd['servo_2'] <= 60
    assert -180 <= cmd['servo_3'] <= 180
    assert -90 <= cmd['servo_4'] <= 90
    assert 0 <= cmd['servo_5'] <= 1

    print("\n✓ Safety limits working correctly!")

# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Square Peg Robot Controller")
    parser.add_argument('--test', action='store_true', help="Run tests only")
    parser.add_argument('--max-steps', type=int, help="Maximum control steps")
    parser.add_argument('--checkpoint', type=str, help="Path to model checkpoint")
    args = parser.parse_args()

    if args.test:
        # Run tests
        test_inference()
        test_components()
    else:
        print("\n" + "="*50)
        print("SQUARE PEG ROBOT CONTROLLER")
        print("="*50)
        print("\nIMPORTANT: Replace DummyServoController with your hardware implementation!\n")

        # Initialize your servo controller here
        # Example:
        # from your_hardware_lib import RealServoController
        # controller = RealServoController()

        # For testing, use dummy controller
        controller = DummyServoController()

        # Create and run robot
        robot = SquarePegRobot(controller, checkpoint_path=args.checkpoint)

        if args.max_steps:
            robot.run(max_steps=args.max_steps)
        else:
            robot.run()