#!/usr/bin/env python3
"""
Test script for rerun visualization with OpenPI-LeRobot adapter.
Tests the visualization without requiring real hardware.
"""

import numpy as np
import time
import logging

# Import the visualization utilities
from visualization_openpi import (
    init_rerun_openpi,
    log_cameras,
    log_motor_states,
    log_actions,
    log_action_horizon,
    log_performance_metrics,
    log_openpi_data,
    shutdown_rerun,
    MOTOR_NAMES
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_synthetic_data():
    """Generate synthetic data for testing visualization."""
    # Create dummy camera images
    images = {
        'follower': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
        'observer': np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    }

    # Create dummy motor states (6 DOF)
    state = np.array([
        21.0,   # shoulder_pan
        -6.0,   # shoulder_lift
        30.0,   # elbow_flex
        -75.0,  # wrist_flex
        -62.0,  # wrist_roll
        0.5     # gripper (0-1)
    ])

    # Create dummy action
    action = state + np.random.randn(6) * 2.0

    # Create dummy predictions (15 timesteps)
    predictions = np.zeros((15, 6))
    for t in range(15):
        predictions[t] = state + np.random.randn(6) * (t + 1) * 0.5

    return images, state, action, predictions


def test_individual_functions():
    """Test individual visualization functions."""
    logger.info("Testing individual visualization functions...")

    # Initialize rerun
    init_rerun_openpi("test_individual", spawn_viewer=True)

    images, state, action, predictions = generate_synthetic_data()

    # Test camera logging
    logger.info("Testing camera logging...")
    log_cameras(images)
    time.sleep(0.5)

    # Test motor state logging
    logger.info("Testing motor state logging...")
    log_motor_states(state, MOTOR_NAMES)
    time.sleep(0.5)

    # Test action logging
    logger.info("Testing action logging...")
    log_actions(action, MOTOR_NAMES)
    time.sleep(0.5)

    # Test action horizon logging
    logger.info("Testing action horizon logging...")
    log_action_horizon(predictions, current_step=0, motor_names=MOTOR_NAMES)
    time.sleep(0.5)

    # Test performance metrics
    logger.info("Testing performance metrics...")
    log_performance_metrics(
        inference_time=0.025,
        control_dt=0.066,
        buffer_size=10,
        fps_actual=14.8,
        fps_target=15.0
    )

    logger.info("Individual function tests complete!")


def test_control_loop_simulation():
    """Simulate a control loop with visualization."""
    logger.info("Starting control loop simulation...")

    # Initialize rerun
    init_rerun_openpi("test_control_loop", spawn_viewer=True)

    # Simulate 100 control steps
    for step in range(100):
        # Generate synthetic data
        images, state, action, predictions = generate_synthetic_data()

        # Create observation dict (mimicking OpenPI format)
        observation = {
            "observation.images.follower_cam": images['follower'],
            "observation.images.observer_cam": images['observer'],
            "observation.state": state,
            "task": "Place the block onto the two pegs."
        }

        # Simulate varying performance metrics
        metrics = {
            'control_dt': 0.066 + np.random.randn() * 0.01,
            'buffer_size': max(0, 15 - (step % 20)),
            'fps_target': 15.0,
            'fps_actual': 15.0 + np.random.randn() * 0.5
        }

        # Add inference time every 10 steps (simulating 2Hz inference)
        if step % 10 == 0:
            metrics['inference_time'] = 0.025 + np.random.randn() * 0.005
            new_predictions = predictions
        else:
            new_predictions = None

        # Log everything using the combined function
        log_openpi_data(
            observation=observation,
            state=state,
            action=action,
            predictions=new_predictions,
            metrics=metrics,
            frame_index=step,
            timestamp=step * 0.066  # 15Hz control rate
        )

        # Simulate control rate
        time.sleep(0.066)

        if step % 20 == 0:
            logger.info(f"Step {step}/100 - Buffer: {metrics['buffer_size']}, "
                       f"FPS: {metrics['fps_actual']:.1f}")

    logger.info("Control loop simulation complete!")


def main():
    """Run all tests."""
    import argparse

    parser = argparse.ArgumentParser(description="Test rerun visualization for OpenPI")
    parser.add_argument('--mode', choices=['individual', 'loop', 'both'],
                       default='both', help='Test mode')
    parser.add_argument('--save', type=str, help='Save to .rrd file instead of viewing')
    args = parser.parse_args()

    try:
        if args.mode in ['individual', 'both']:
            test_individual_functions()
            time.sleep(2)  # Pause between tests

        if args.mode in ['loop', 'both']:
            test_control_loop_simulation()

        logger.info("All tests completed successfully!")
        logger.info("Check the rerun viewer to see the visualized data.")
        input("Press Enter to exit...")

    except Exception as e:
        logger.error(f"Test failed: {e}", exc_info=True)
    finally:
        shutdown_rerun()


if __name__ == "__main__":
    main()