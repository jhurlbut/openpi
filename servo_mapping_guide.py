#!/usr/bin/env python3
"""
Guide for mapping Pi-0.5 model outputs to your servo configuration.

The model outputs 32-dimensional actions (padded from your original 6 dimensions).
These need to be mapped to your specific servo setup.
"""

import numpy as np
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config

class ServoMapper:
    """Maps model outputs to servo commands."""

    def __init__(self, num_servos=6):
        """
        Initialize the servo mapper.

        Args:
            num_servos: Number of servos in your setup (default: 6)
        """
        self.num_servos = num_servos

        # Define servo limits (adjust these to match your hardware)
        # Format: (min_angle, max_angle) in degrees
        self.servo_limits = {
            0: (-90, 90),    # Servo 0: Base rotation
            1: (-45, 45),    # Servo 1: Shoulder
            2: (-60, 60),    # Servo 2: Elbow
            3: (-180, 180),  # Servo 3: Wrist rotation
            4: (-90, 90),    # Servo 4: Wrist pitch
            5: (0, 1),       # Servo 5: Gripper (0=open, 1=closed)
        }

        # Normalization statistics from training
        # These were used during training to normalize actions
        self.action_mean = np.array([-0.00516021, 0.01314623, 0.00233809, 0.02849757, 0.00153464, -0.00157202])
        self.action_std = np.array([0.15329316, 0.30146104, 0.14914393, 0.29470479, 0.22254552, 0.24063511])

    def denormalize_action(self, normalized_action):
        """
        Denormalize the action from model output to raw values.

        Args:
            normalized_action: Normalized action from model (32-dim, but only first 6 are used)

        Returns:
            Denormalized action values (6-dim)
        """
        # Take only the first 6 dimensions (rest are padding)
        action_6d = normalized_action[..., :self.num_servos]

        # Denormalize using training statistics
        denormalized = action_6d * self.action_std + self.action_mean

        return denormalized

    def map_to_servo_commands(self, model_output):
        """
        Map model output to actual servo commands.

        Args:
            model_output: Raw output from the model (32-dim)

        Returns:
            Dictionary with servo commands
        """
        # First denormalize the action
        denormalized_action = self.denormalize_action(model_output)

        # Map to servo angles
        servo_commands = {}
        for i in range(self.num_servos):
            min_angle, max_angle = self.servo_limits[i]

            if i == 5:  # Gripper is special (binary or continuous 0-1)
                # Map to 0-1 range for gripper
                servo_commands[f"servo_{i}_gripper"] = np.clip(denormalized_action[i], 0, 1)
            else:
                # Map normalized value (-1 to 1) to servo angle range
                # Assuming denormalized action is roughly in [-1, 1] range
                normalized_val = np.clip(denormalized_action[i], -1, 1)
                angle = min_angle + (normalized_val + 1) * (max_angle - min_angle) / 2
                servo_commands[f"servo_{i}_angle_deg"] = angle

        return servo_commands


def demonstrate_mapping():
    """Demonstrate how to use the servo mapper with the fine-tuned model."""

    print("=== Servo Mapping Guide for Pi-0.5 Fine-tuned Model ===\n")

    # Load the model
    config = _config.get_config("pi05_square_peg_lora")
    checkpoint_dir = "/media/james/CRUCIALMX500/pi005/openpi/checkpoints/pi05_square_peg_lora/square_peg_lora_finetune/9999"

    print("Loading fine-tuned model...")
    policy = _policy_config.create_trained_policy(
        config,
        checkpoint_dir,
        default_prompt="Place the block onto the two pegs."
    )

    # Create servo mapper
    mapper = ServoMapper(num_servos=6)

    # Create sample observation
    sample_observation = {
        "observation.images.follower_cam": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation.images.observer_cam": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation.state": np.array([0.5, -0.2, 0.3, 0.1, -0.4, 0.8], dtype=np.float32),  # Example state
        "task": "Place the block onto the two pegs.",
    }

    print("\nRunning inference...")
    output = policy.infer(sample_observation)
    actions = output.get("actions", output.get("action", None))

    if actions is not None:
        print(f"\nModel output shape: {actions.shape}")
        print(f"  - Timesteps: {actions.shape[0]}")
        print(f"  - Action dimensions: {actions.shape[1]}")

        # Take the first timestep for this example
        first_action = actions[0]
        print(f"\nFirst timestep action (first 6 values): {first_action[:6]}")

        # Map to servo commands
        servo_commands = mapper.map_to_servo_commands(first_action)

        print("\n=== Servo Commands ===")
        for servo_name, value in servo_commands.items():
            if "gripper" in servo_name:
                print(f"{servo_name}: {value:.3f} (0=open, 1=closed)")
            else:
                print(f"{servo_name}: {value:.1f}°")

        print("\n=== Action Mapping Explanation ===")
        print(f"The model outputs {actions.shape[0]} timesteps with 32 dimensions each")
        print("Your robot uses only the first 6 dimensions:")
        print("  - Dimensions 0-5: Your actual servo controls")
        print("  - Dimensions 6-31: Padding (ignored)")
        print("\nThe first 6 dimensions correspond to:")
        print("  - Dim 0: Base rotation servo")
        print("  - Dim 1: Shoulder servo")
        print("  - Dim 2: Elbow servo")
        print("  - Dim 3: Wrist rotation servo")
        print("  - Dim 4: Wrist pitch servo")
        print("  - Dim 5: Gripper servo (0=open, 1=closed)")

        print("\n=== Integration with Your Hardware ===")
        print("To use these commands with your servo controller:")
        print("1. Take the servo angle/position values from the mapping")
        print("2. Convert to your servo controller's format (e.g., PWM values)")
        print("3. Send commands to your servos at the appropriate control frequency")
        print("4. The model expects to run at ~10-30 Hz for smooth control")

    return policy, mapper


def create_realtime_controller():
    """Example of a real-time controller for your servo system."""

    print("\n=== Real-time Controller Example ===\n")

    code = '''
import time
import numpy as np
# Import your servo control library (e.g., pypot, dynamixel_sdk, etc.)
# from your_servo_lib import ServoController

class RobotController:
    def __init__(self, policy, mapper):
        self.policy = policy
        self.mapper = mapper
        # self.servo_controller = ServoController()  # Initialize your hardware

    def control_loop(self, get_observation_fn, control_rate_hz=10):
        """Main control loop.

        Args:
            get_observation_fn: Function that returns current observation
            control_rate_hz: Control frequency in Hz
        """
        dt = 1.0 / control_rate_hz

        while True:
            start_time = time.time()

            # Get current observation from cameras and sensors
            observation = get_observation_fn()

            # Get action from model
            output = self.policy.infer(observation)
            actions = output.get("actions", output.get("action", None))

            if actions is not None:
                # Map to servo commands
                servo_commands = self.mapper.map_to_servo_commands(actions)

                # Send to servos (implement based on your hardware)
                # for servo_id, angle in enumerate(servo_commands.values()):
                #     self.servo_controller.set_position(servo_id, angle)

                print(f"Sending commands: {servo_commands}")

            # Maintain control rate
            elapsed = time.time() - start_time
            if elapsed < dt:
                time.sleep(dt - elapsed)

# Usage:
# controller = RobotController(policy, mapper)
# controller.control_loop(get_observation_function)
'''

    print(code)


if __name__ == "__main__":
    # Run the demonstration
    policy, mapper = demonstrate_mapping()

    # Show real-time controller example
    create_realtime_controller()

    print("\n✅ Servo mapping guide complete!")
    print("\nKey points:")
    print("1. Model outputs 32D actions, but only first 6 are meaningful for your robot")
    print("2. Actions are normalized - denormalize using training statistics")
    print("3. Map denormalized values to your servo angle ranges")
    print("4. Integrate with your servo control library for real hardware")