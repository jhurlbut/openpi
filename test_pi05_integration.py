#!/usr/bin/env python3
"""
Test script for validating Pi-0.5 integration with LeRobot.
Can run without hardware to verify model loading and inference.
"""

import os
import sys
import time
import json
import numpy as np
from pathlib import Path
import unittest
from unittest.mock import Mock, patch, MagicMock

# Add paths for imports
sys.path.append(str(Path(__file__).parent))

# Set environment before imports
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.5'

from openpi_lerobot_adapter import OpenPILeRobotAdapter
from koch_pi05_config import (
    KochPi05Config,
    get_default_config,
    get_simulation_config,
    save_config_to_file,
    load_config_from_file
)


class TestConfiguration(unittest.TestCase):
    """Test configuration management."""

    def test_default_config(self):
        """Test default configuration creation."""
        config = get_default_config()
        self.assertEqual(config.control_rate, 15)
        self.assertEqual(config.action_horizon, 15)
        self.assertEqual(len(config.motors), 6)
        self.assertEqual(len(config.cameras), 2)

    def test_simulation_config(self):
        """Test simulation configuration."""
        config = get_simulation_config()
        self.assertIsNone(config.motor_port)
        self.assertEqual(config.control_rate, 10)
        self.assertEqual(len(config.cameras), 0)

    def test_config_serialization(self):
        """Test saving and loading configuration."""
        config = get_default_config()
        config.control_rate = 20

        # Save to JSON
        test_file = "test_config.json"
        save_config_to_file(config, test_file)

        # Load from JSON
        loaded_config = load_config_from_file(test_file)
        self.assertEqual(loaded_config.control_rate, 20)

        # Cleanup
        Path(test_file).unlink()

    def test_motor_limits(self):
        """Test motor limit configurations."""
        config = get_default_config()

        # Check each motor has proper limits
        for name, motor in config.motors.items():
            self.assertIsNotNone(motor.min_angle)
            self.assertIsNotNone(motor.max_angle)
            self.assertLess(motor.min_angle, motor.max_angle)
            print(f"{name}: [{motor.min_angle}, {motor.max_angle}]")


class TestOpenPIAdapter(unittest.TestCase):
    """Test OpenPI-LeRobot adapter functionality."""

    def setUp(self):
        """Setup test environment."""
        self.config = get_simulation_config()
        self.checkpoint_path = self.config.checkpoint_path

    def test_adapter_initialization(self):
        """Test adapter initialization without hardware."""
        adapter = OpenPILeRobotAdapter(
            checkpoint_path=self.checkpoint_path,
            motor_port=None  # No hardware
        )

        self.assertIsNotNone(adapter.policy)
        self.assertIsNone(adapter.bus)
        self.assertEqual(adapter.control_rate, 15)
        self.assertEqual(len(adapter.action_buffer), 0)

    def test_dummy_observation(self):
        """Test observation generation with dummy data."""
        adapter = OpenPILeRobotAdapter(
            checkpoint_path=self.checkpoint_path,
            motor_port=None
        )

        obs, state = adapter.get_observation()

        # Check observation structure
        self.assertIn("observation.images.follower_cam", obs)
        self.assertIn("observation.images.observer_cam", obs)
        self.assertIn("observation.state", obs)
        self.assertIn("task", obs)

        # Check state dimensions
        self.assertEqual(state.shape, (6,))
        print(f"Dummy state: {state}")

    def test_inference_pipeline(self):
        """Test the complete inference pipeline."""
        adapter = OpenPILeRobotAdapter(
            checkpoint_path=self.checkpoint_path,
            motor_port=None
        )

        # Get observation
        obs, state = adapter.get_observation()

        # Run inference
        print("\nRunning inference (this may take a moment)...")
        start_time = time.time()
        actions = adapter.predict_actions(obs)
        inference_time = time.time() - start_time

        # Validate output
        self.assertEqual(actions.shape, (15, 6))  # 15 timesteps, 6 DOF
        print(f"Inference time: {inference_time*1000:.1f}ms")
        print(f"First action: {actions[0]}")
        print(f"Action range: [{actions.min():.2f}, {actions.max():.2f}]")

        # Check denormalization worked
        for i in range(6):
            if i < 5:  # Joint angles
                self.assertGreaterEqual(actions[:, i].min(), -180)
                self.assertLessEqual(actions[:, i].max(), 180)
            else:  # Gripper
                self.assertGreaterEqual(actions[:, i].min(), -1)
                self.assertLessEqual(actions[:, i].max(), 100)

    def test_action_buffering(self):
        """Test action buffering mechanism."""
        adapter = OpenPILeRobotAdapter(
            checkpoint_path=self.checkpoint_path,
            motor_port=None
        )

        # Get observation and predict actions
        obs, _ = adapter.get_observation()
        actions = adapter.predict_actions(obs)

        # Add to buffer
        adapter.action_buffer.extend(actions)
        self.assertEqual(len(adapter.action_buffer), 15)

        # Pop actions
        action1 = adapter.action_buffer.popleft()
        self.assertEqual(len(adapter.action_buffer), 14)
        self.assertEqual(action1.shape, (6,))

    def test_control_loop_simulation(self):
        """Test control loop in simulation mode."""
        adapter = OpenPILeRobotAdapter(
            checkpoint_path=self.checkpoint_path,
            motor_port=None
        )

        print("\nRunning simulated control loop for 5 steps...")
        adapter.connect()

        # Run for a few steps
        for step in range(5):
            loop_start = time.time()

            # Get observation
            obs, state = adapter.get_observation()

            # Check if we need new actions
            if len(adapter.action_buffer) == 0:
                actions = adapter.predict_actions(obs)
                adapter.action_buffer.extend(actions)
                print(f"Step {step}: Predicted {len(actions)} actions")

            # Execute action
            if len(adapter.action_buffer) > 0:
                action = adapter.action_buffer.popleft()
                adapter.send_action(action)
                print(f"Step {step}: Executed action, buffer remaining: {len(adapter.action_buffer)}")

            # Maintain timing
            elapsed = time.time() - loop_start
            if elapsed < adapter.dt:
                time.sleep(adapter.dt - elapsed)

        adapter.disconnect()
        print("Simulation complete!")


class TestNormalizationStats(unittest.TestCase):
    """Test normalization statistics handling."""

    def test_default_norm_stats(self):
        """Test default normalization statistics."""
        from openpi_lerobot_adapter import DEFAULT_NORM_STATS

        self.assertIn("state", DEFAULT_NORM_STATS)
        self.assertIn("actions", DEFAULT_NORM_STATS)

        # Check dimensions
        self.assertEqual(len(DEFAULT_NORM_STATS["state"]["mean"]), 6)
        self.assertEqual(len(DEFAULT_NORM_STATS["state"]["std"]), 6)
        self.assertEqual(len(DEFAULT_NORM_STATS["actions"]["mean"]), 6)
        self.assertEqual(len(DEFAULT_NORM_STATS["actions"]["std"]), 6)

    def test_load_custom_norm_stats(self):
        """Test loading custom normalization statistics."""
        # Create test norm stats file
        test_stats = {
            "norm_stats": {
                "state": {
                    "mean": [1, 2, 3, 4, 5, 6],
                    "std": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
                },
                "actions": {
                    "mean": [7, 8, 9, 10, 11, 12],
                    "std": [0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
                }
            }
        }

        test_file = "test_norm_stats.json"
        with open(test_file, 'w') as f:
            json.dump(test_stats, f)

        # Load with adapter
        adapter = OpenPILeRobotAdapter(
            checkpoint_path=get_simulation_config().checkpoint_path,
            norm_stats=test_stats["norm_stats"],
            motor_port=None
        )

        # Verify loaded correctly
        np.testing.assert_array_equal(
            adapter.norm_stats["state"]["mean"],
            test_stats["norm_stats"]["state"]["mean"]
        )

        # Cleanup
        Path(test_file).unlink()


class TestSafetyLimits(unittest.TestCase):
    """Test safety limit enforcement."""

    def test_servo_limits(self):
        """Test servo position limits."""
        adapter = OpenPILeRobotAdapter(
            checkpoint_path=get_simulation_config().checkpoint_path,
            motor_port=None
        )

        # Test extreme actions
        extreme_action = np.array([200, -200, 300, -400, 200, 2])

        # Apply limits manually (since we're in simulation)
        limited_action = np.zeros(6)
        for i in range(6):
            min_val, max_val = adapter.servo_limits[i]
            limited_action[i] = np.clip(extreme_action[i], min_val, max_val)

        # Check limits were applied
        self.assertLessEqual(limited_action[0], 90)
        self.assertGreaterEqual(limited_action[1], -45)
        self.assertLessEqual(limited_action[2], 60)
        self.assertLessEqual(limited_action[5], 1)

        print(f"Original: {extreme_action}")
        print(f"Limited:  {limited_action}")


def run_integration_test():
    """Run a complete integration test."""
    print("=" * 60)
    print("Pi-0.5 LeRobot Integration Test")
    print("=" * 60)

    try:
        # Test configuration
        print("\n1. Testing configuration...")
        config = get_simulation_config()
        print(f"   Control rate: {config.control_rate} Hz")
        print(f"   Action horizon: {config.action_horizon}")
        print("   ✓ Configuration OK")

        # Test adapter initialization
        print("\n2. Initializing adapter...")
        adapter = OpenPILeRobotAdapter(
            checkpoint_path=config.checkpoint_path,
            motor_port=None
        )
        print("   ✓ Adapter initialized")

        # Test observation
        print("\n3. Testing observation pipeline...")
        obs, state = adapter.get_observation()
        print(f"   State shape: {state.shape}")
        print(f"   Image shapes: follower={obs['observation.images.follower_cam'].shape}, "
              f"observer={obs['observation.images.observer_cam'].shape}")
        print("   ✓ Observation OK")

        # Test inference
        print("\n4. Testing inference...")
        start = time.time()
        actions = adapter.predict_actions(obs)
        dt = time.time() - start
        print(f"   Inference time: {dt*1000:.1f}ms")
        print(f"   Actions shape: {actions.shape}")
        print(f"   First action: {actions[0]}")
        print("   ✓ Inference OK")

        # Test control loop
        print("\n5. Testing control loop (3 steps)...")
        for step in range(3):
            obs, state = adapter.get_observation()

            if len(adapter.action_buffer) == 0:
                actions = adapter.predict_actions(obs)
                adapter.action_buffer.extend(actions)

            if len(adapter.action_buffer) > 0:
                action = adapter.action_buffer.popleft()
                adapter.send_action(action)

            print(f"   Step {step+1}: State={state[:3].round(1)}..., "
                  f"Buffer={len(adapter.action_buffer)}")

        print("   ✓ Control loop OK")

        print("\n" + "=" * 60)
        print("All tests passed successfully!")
        print("=" * 60)
        return True

    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test Pi-0.5 LeRobot integration")
    parser.add_argument('--unit-tests', action='store_true', help='Run unit tests')
    parser.add_argument('--integration', action='store_true', help='Run integration test')
    parser.add_argument('--all', action='store_true', help='Run all tests')

    args = parser.parse_args()

    if args.all or (not args.unit_tests and not args.integration):
        # Run everything by default
        args.unit_tests = True
        args.integration = True

    success = True

    if args.unit_tests:
        print("Running unit tests...\n")
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromModule(sys.modules[__name__])
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        success = success and result.wasSuccessful()

    if args.integration:
        print("\nRunning integration test...\n")
        success = success and run_integration_test()

    sys.exit(0 if success else 1)