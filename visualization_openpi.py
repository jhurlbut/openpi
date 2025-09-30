#!/usr/bin/env python3
"""
Visualization utilities for OpenPI-LeRobot integration using rerun.io
"""

import os
import numpy as np
import rerun as rr
from typing import Dict, Any, Optional, List


def init_rerun_openpi(
    session_name: str = "openpi_control",
    spawn_viewer: bool = True,
    memory_limit: str = "10%",
    save_path: Optional[str] = None
) -> None:
    """Initialize rerun for OpenPI visualization.

    Args:
        session_name: Name of the rerun session
        spawn_viewer: Whether to spawn local viewer
        memory_limit: Memory limit for rerun (e.g., "10%", "500MB")
        save_path: If provided, save to .rrd file instead of live viewing
    """
    # Set batch size for flushing
    batch_size = os.getenv("RERUN_FLUSH_NUM_BYTES", "8000")
    os.environ["RERUN_FLUSH_NUM_BYTES"] = batch_size

    # Initialize rerun
    rr.init(session_name)

    if save_path:
        # Save to file mode
        rr.save(save_path)
    elif spawn_viewer:
        # Spawn local viewer
        rr.spawn(memory_limit=memory_limit)
    else:
        # Serve for remote viewing
        web_port = int(os.getenv("RERUN_WEB_PORT", "9090"))
        ws_port = int(os.getenv("RERUN_WS_PORT", "9087"))
        rr.serve(open_browser=False, web_port=web_port, ws_port=ws_port)


def log_cameras(images: Dict[str, np.ndarray]) -> None:
    """Log camera images to rerun.

    Args:
        images: Dictionary of camera name to image array (RGB, uint8)
    """
    for camera_name, image in images.items():
        if image is not None:
            # Ensure image is in correct format
            if image.dtype != np.uint8:
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = image.astype(np.uint8)

            rr.log(f"cameras/{camera_name}", rr.Image(image))


def log_motor_states(
    states: np.ndarray,
    motor_names: Optional[List[str]] = None
) -> None:
    """Log current motor states to rerun.

    Args:
        states: Array of motor positions (6 DOF)
        motor_names: Optional list of motor names
    """
    if motor_names is None:
        motor_names = [
            "shoulder_pan", "shoulder_lift", "elbow_flex",
            "wrist_flex", "wrist_roll", "gripper"
        ]

    for i, (name, value) in enumerate(zip(motor_names, states)):
        rr.log(f"state/{name}", rr.Scalar(float(value)))


def log_actions(
    actions: np.ndarray,
    motor_names: Optional[List[str]] = None,
    prefix: str = "action"
) -> None:
    """Log motor actions to rerun.

    Args:
        actions: Array of motor commands (6 DOF)
        motor_names: Optional list of motor names
        prefix: Prefix for logging path
    """
    if motor_names is None:
        motor_names = [
            "shoulder_pan", "shoulder_lift", "elbow_flex",
            "wrist_flex", "wrist_roll", "gripper"
        ]

    for i, (name, value) in enumerate(zip(motor_names, actions)):
        rr.log(f"{prefix}/{name}", rr.Scalar(float(value)))


def log_action_horizon(
    predictions: np.ndarray,
    current_step: int = 0,
    motor_names: Optional[List[str]] = None
) -> None:
    """Log predicted action horizon (15 timesteps) to rerun.

    Args:
        predictions: Array of predicted actions (15, 6)
        current_step: Current execution step in the horizon
        motor_names: Optional list of motor names
    """
    if motor_names is None:
        motor_names = [
            "shoulder_pan", "shoulder_lift", "elbow_flex",
            "wrist_flex", "wrist_roll", "gripper"
        ]

    # Log each timestep's predictions
    for t in range(predictions.shape[0]):
        for i, name in enumerate(motor_names):
            # Mark current step differently
            if t == current_step:
                rr.log(f"predictions/current/{name}",
                      rr.Scalar(float(predictions[t, i])))
            else:
                rr.log(f"predictions/t{t:02d}/{name}",
                      rr.Scalar(float(predictions[t, i])))


def log_performance_metrics(
    inference_time: Optional[float] = None,
    control_dt: Optional[float] = None,
    buffer_size: Optional[int] = None,
    fps_actual: Optional[float] = None,
    fps_target: Optional[float] = None
) -> None:
    """Log performance metrics to rerun.

    Args:
        inference_time: Time taken for inference in seconds
        control_dt: Control loop iteration time
        buffer_size: Number of actions in buffer
        fps_actual: Actual frames per second
        fps_target: Target frames per second
    """
    if inference_time is not None:
        rr.log("metrics/inference_time_ms", rr.Scalar(inference_time * 1000))

    if control_dt is not None:
        rr.log("metrics/control_dt_ms", rr.Scalar(control_dt * 1000))

    if buffer_size is not None:
        rr.log("metrics/action_buffer_size", rr.Scalar(float(buffer_size)))

    if fps_actual is not None:
        rr.log("metrics/fps_actual", rr.Scalar(fps_actual))

    if fps_target is not None:
        rr.log("metrics/fps_target", rr.Scalar(fps_target))


def log_safety_status(
    limits_hit: Dict[str, bool] = None,
    clipping_applied: Dict[str, float] = None,
    emergency_stop: bool = False
) -> None:
    """Log safety-related information to rerun.

    Args:
        limits_hit: Dictionary of which motors hit limits
        clipping_applied: Amount of clipping applied to each motor
        emergency_stop: Whether emergency stop is active
    """
    if limits_hit:
        for motor, hit in limits_hit.items():
            rr.log(f"safety/limits_hit/{motor}", rr.Scalar(1.0 if hit else 0.0))

    if clipping_applied:
        for motor, amount in clipping_applied.items():
            rr.log(f"safety/clipping/{motor}", rr.Scalar(amount))

    rr.log("safety/emergency_stop", rr.Scalar(1.0 if emergency_stop else 0.0))


def log_openpi_data(
    observation: Dict[str, Any],
    state: np.ndarray,
    action: Optional[np.ndarray] = None,
    predictions: Optional[np.ndarray] = None,
    metrics: Optional[Dict[str, float]] = None,
    frame_index: Optional[int] = None,
    timestamp: Optional[float] = None
) -> None:
    """Combined logging function for OpenPI control loop.

    Args:
        observation: Dictionary containing camera images and state
        state: Current motor states
        action: Action being executed
        predictions: Full action horizon predictions (15, 6)
        metrics: Performance metrics dictionary
        frame_index: Current frame index
        timestamp: Current timestamp
    """
    # Set time context
    if frame_index is not None:
        rr.set_time_sequence("frame_index", frame_index)
    if timestamp is not None:
        rr.set_time_seconds("timestamp", timestamp)

    # Log camera images
    if "observation.images.follower_cam" in observation:
        log_cameras({
            "follower": observation["observation.images.follower_cam"],
            "observer": observation.get("observation.images.observer_cam")
        })

    # Log motor states
    if state is not None:
        log_motor_states(state)

    # Log current action
    if action is not None:
        log_actions(action)

    # Log predictions
    if predictions is not None:
        log_action_horizon(predictions)

    # Log metrics
    if metrics:
        log_performance_metrics(**metrics)


def create_rerun_blueprint() -> None:
    """Create a rerun blueprint for optimal layout of OpenPI visualization."""
    # This creates a layout with:
    # - Top row: Camera views
    # - Middle row: Motor states and actions
    # - Bottom row: Predictions and metrics

    # Note: Blueprint API is still evolving in rerun
    # This is a placeholder for future layout configuration
    pass


def shutdown_rerun() -> None:
    """Properly shutdown rerun viewer."""
    try:
        rr.disconnect()
    except:
        pass


# Motor name constants for convenience
MOTOR_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]


if __name__ == "__main__":
    # Test visualization
    print("Testing OpenPI visualization utilities...")

    # Initialize rerun
    init_rerun_openpi("test_openpi_viz", spawn_viewer=True)

    # Create dummy data
    dummy_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    dummy_state = np.array([0, -10, 20, -70, -60, 0.5])
    dummy_action = np.array([5, -15, 25, -75, -65, 0.7])
    dummy_predictions = np.random.randn(15, 6) * 10

    # Log test data
    for i in range(100):
        rr.set_time_sequence("frame", i)

        log_cameras({"follower": dummy_image, "observer": dummy_image})
        log_motor_states(dummy_state + np.random.randn(6) * 0.1)
        log_actions(dummy_action + np.random.randn(6) * 0.1)

        if i % 10 == 0:  # New predictions every 10 frames
            log_action_horizon(dummy_predictions)
            log_performance_metrics(
                inference_time=0.025,
                control_dt=0.066,
                buffer_size=15 - (i % 15),
                fps_actual=14.8,
                fps_target=15.0
            )

        import time
        time.sleep(0.1)

    print("Test complete! Check rerun viewer.")
    input("Press Enter to exit...")
    shutdown_rerun()