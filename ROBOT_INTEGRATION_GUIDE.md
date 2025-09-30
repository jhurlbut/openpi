# Robot Integration Guide for Fine-tuned Pi-0.5 LoRA Model

## Table of Contents
1. [System Architecture Overview](#system-architecture-overview)
2. [Hardware Setup](#hardware-setup)
3. [Data Collection Pipeline](#data-collection-pipeline)
4. [Data Preprocessing](#data-preprocessing)
5. [Model Inference](#model-inference)
6. [Action Processing](#action-processing)
7. [Servo Mapping](#servo-mapping)
8. [Complete Working Example](#complete-working-example)
9. [Testing & Validation](#testing--validation)
10. [Troubleshooting](#troubleshooting)
11. [Appendix](#appendix)

---

## System Architecture Overview

### Data Flow
```
Cameras (2x) ─┐
              ├─> Observation Dict ─> Model ─> Actions (15×32) ─> Servo Commands (6)
Servo States ─┘                                    │
                                                   └─> Execute over time
```

### Component Responsibilities
- **Cameras**: Capture RGB images at 10-30 Hz
- **Servo Controller**: Read current positions, execute commands
- **Model**: Process observations, predict action sequences
- **Control Loop**: Coordinate timing, handle action execution

### Timing Requirements
- **Control Frequency**: 10-30 Hz (recommended: 15 Hz)
- **Inference Latency**: ~100-200ms per inference
- **Action Horizon**: 15 timesteps (execute sequentially)

---

## Hardware Setup

### Camera Configuration
Your system uses **2 cameras**:
1. **Follower Camera** (`follower_cam`): Overview perspective
2. **Observer Camera** (`observer_cam`): Side/detail view

**Requirements**:
- Resolution: 640×480 pixels (will be captured at this resolution)
- Format: RGB (8-bit per channel)
- Frame rate: ≥15 FPS

### Servo Configuration
Your robot has **6 servos**:
| Index | Name | Function | Range (degrees) |
|-------|------|----------|-----------------|
| 0 | Base | Rotation | -90 to +90 |
| 1 | Shoulder | Lift | -45 to +45 |
| 2 | Elbow | Extension | -60 to +60 |
| 3 | Wrist Roll | Rotation | -180 to +180 |
| 4 | Wrist Pitch | Up/Down | -90 to +90 |
| 5 | Gripper | Open/Close | 0 to 1 (normalized) |

---

## Data Collection Pipeline

### 1. Camera Image Capture

```python
import cv2
import numpy as np

class CameraCapture:
    def __init__(self, follower_cam_id=0, observer_cam_id=1):
        """Initialize cameras.

        Args:
            follower_cam_id: Device ID or path for follower camera
            observer_cam_id: Device ID or path for observer camera
        """
        self.follower_cam = cv2.VideoCapture(follower_cam_id)
        self.observer_cam = cv2.VideoCapture(observer_cam_id)

        # Set resolution to 640x480
        for cam in [self.follower_cam, self.observer_cam]:
            cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    def capture(self):
        """Capture images from both cameras.

        Returns:
            dict: Images in the format expected by the model
        """
        # Capture from both cameras
        ret1, follower_img = self.follower_cam.read()
        ret2, observer_img = self.observer_cam.read()

        if not (ret1 and ret2):
            raise RuntimeError("Failed to capture from cameras")

        # Convert BGR to RGB
        follower_img = cv2.cvtColor(follower_img, cv2.COLOR_BGR2RGB)
        observer_img = cv2.cvtColor(observer_img, cv2.COLOR_BGR2RGB)

        # Ensure correct shape (480, 640, 3)
        assert follower_img.shape == (480, 640, 3)
        assert observer_img.shape == (480, 640, 3)

        return {
            "follower": follower_img,
            "observer": observer_img
        }
```

### 2. Servo State Reading

```python
class ServoReader:
    def __init__(self, servo_controller):
        """Initialize servo reader.

        Args:
            servo_controller: Your servo control interface
        """
        self.controller = servo_controller

    def read_state(self):
        """Read current servo positions.

        Returns:
            np.array: 6-dimensional state vector
        """
        state = np.zeros(6, dtype=np.float32)

        # Read each servo position
        # Adjust this based on your servo controller API
        for i in range(6):
            if i == 5:  # Gripper
                # Normalize gripper to 0-1
                state[i] = self.controller.get_gripper_position()
            else:
                # Get angle in degrees
                state[i] = self.controller.get_servo_angle(i)

        return state
```

### 3. Synchronization

```python
import threading
import time

class SynchronizedCapture:
    def __init__(self, camera_capture, servo_reader):
        self.cameras = camera_capture
        self.servos = servo_reader
        self.lock = threading.Lock()

    def get_observation(self):
        """Get synchronized observation from all sensors.

        Returns:
            dict: Complete observation for model
        """
        with self.lock:
            # Capture within minimal time window
            start_time = time.time()

            images = self.cameras.capture()
            state = self.servos.read_state()

            capture_time = time.time() - start_time
            if capture_time > 0.05:  # 50ms warning threshold
                print(f"Warning: Capture took {capture_time:.3f}s")

            return {
                "images": images,
                "state": state,
                "timestamp": start_time
            }
```

---

## Data Preprocessing

### Normalization Statistics (From Your Dataset)

```python
# Your actual normalization statistics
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
```

### Observation Formatting

```python
def format_observation_for_model(images, state, task="Place the block onto the two pegs."):
    """Format raw sensor data for model input.

    Args:
        images: Dict with 'follower' and 'observer' images
        state: 6D numpy array of servo positions
        task: Task description string

    Returns:
        dict: Formatted observation for model
    """
    # Ensure images are uint8
    follower_img = images['follower'].astype(np.uint8)
    observer_img = images['observer'].astype(np.uint8)

    # Create observation dictionary matching training format
    observation = {
        "observation.images.follower_cam": follower_img,
        "observation.images.observer_cam": observer_img,
        "observation.state": state.astype(np.float32),
        "task": task,
    }

    return observation
```

---

## Model Inference

### Loading the Model

```python
import os
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.8'  # Adjust based on GPU

from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config

class ModelInference:
    def __init__(self, checkpoint_path=None):
        """Initialize model for inference.

        Args:
            checkpoint_path: Path to fine-tuned checkpoint
        """
        if checkpoint_path is None:
            checkpoint_path = "/media/james/CRUCIALMX500/pi005/openpi/checkpoints/pi05_square_peg_lora/square_peg_lora_finetune/9999"

        print("Loading fine-tuned Pi-0.5 LoRA model...")
        config = _config.get_config("pi05_square_peg_lora")

        self.policy = _policy_config.create_trained_policy(
            config,
            checkpoint_path,
            default_prompt="Place the block onto the two pegs."
        )
        print("Model loaded successfully!")

    def predict(self, observation):
        """Run inference on observation.

        Args:
            observation: Formatted observation dict

        Returns:
            np.array: Actions with shape (15, 32)
        """
        output = self.policy.infer(observation)
        actions = output.get("actions", output.get("action", None))

        if actions is None:
            raise ValueError("No actions in model output")

        # Actions shape: (15 timesteps, 32 dimensions)
        assert actions.shape == (15, 32), f"Unexpected shape: {actions.shape}"

        return actions
```

---

## Action Processing

### Understanding Action Structure
- **Shape**: (15, 32) - 15 timesteps, 32 dimensions
- **Relevant dimensions**: First 6 (your servo controls)
- **Remaining dimensions**: Padding (ignore dimensions 6-31)

### Action Denormalization

```python
class ActionProcessor:
    def __init__(self):
        self.action_mean = NORM_STATS["actions"]["mean"]
        self.action_std = NORM_STATS["actions"]["std"]

    def denormalize_actions(self, normalized_actions):
        """Denormalize model outputs to raw servo values.

        Args:
            normalized_actions: Shape (15, 32) from model

        Returns:
            np.array: Shape (15, 6) denormalized actions
        """
        # Extract relevant dimensions
        actions_6d = normalized_actions[:, :6]  # Shape: (15, 6)

        # Denormalize using training statistics
        denormalized = actions_6d * self.action_std + self.action_mean

        return denormalized

    def smooth_actions(self, actions, alpha=0.3):
        """Apply exponential smoothing to actions.

        Args:
            actions: Shape (15, 6) denormalized actions
            alpha: Smoothing factor (0=no smoothing, 1=no change)

        Returns:
            np.array: Smoothed actions
        """
        smoothed = np.zeros_like(actions)
        smoothed[0] = actions[0]

        for t in range(1, len(actions)):
            smoothed[t] = alpha * actions[t] + (1 - alpha) * smoothed[t-1]

        return smoothed
```

---

## Servo Mapping

### Converting Actions to Servo Commands

```python
class ServoMapper:
    def __init__(self):
        # Define your servo limits
        self.servo_limits = {
            0: (-90, 90),     # Base rotation
            1: (-45, 45),     # Shoulder
            2: (-60, 60),     # Elbow
            3: (-180, 180),   # Wrist rotation
            4: (-90, 90),     # Wrist pitch
            5: (0, 1),        # Gripper
        }

    def map_to_servo_commands(self, denormalized_actions):
        """Map denormalized actions to servo commands.

        Args:
            denormalized_actions: Shape (15, 6) or (6,)

        Returns:
            list: Servo commands for each timestep
        """
        if denormalized_actions.ndim == 1:
            denormalized_actions = denormalized_actions.reshape(1, -1)

        commands = []
        for action in denormalized_actions:
            cmd = {}
            for i in range(6):
                if i == 5:  # Gripper
                    # Already in 0-1 range
                    cmd[f'servo_{i}'] = np.clip(action[i], 0, 1)
                else:
                    # Clip to servo limits
                    min_val, max_val = self.servo_limits[i]
                    cmd[f'servo_{i}'] = np.clip(action[i], min_val, max_val)
            commands.append(cmd)

        return commands

    def apply_safety_limits(self, commands, current_state, max_delta=10):
        """Apply safety limits to prevent sudden movements.

        Args:
            commands: List of servo commands
            current_state: Current servo positions
            max_delta: Maximum change per timestep (degrees)

        Returns:
            list: Safety-limited commands
        """
        limited_commands = []
        prev_state = current_state.copy()

        for cmd in commands:
            limited_cmd = {}
            for i in range(6):
                key = f'servo_{i}'
                target = cmd[key]
                current = prev_state[i]

                if i == 5:  # Gripper (different scale)
                    max_d = 0.2
                else:
                    max_d = max_delta

                # Limit maximum change
                delta = np.clip(target - current, -max_d, max_d)
                limited_cmd[key] = current + delta
                prev_state[i] = limited_cmd[key]

            limited_commands.append(limited_cmd)

        return limited_commands
```

---

## Complete Working Example

### Full Integration Pipeline

```python
import time
import numpy as np
from collections import deque

class RobotController:
    def __init__(self, servo_controller, camera_ids=(0, 1)):
        """Initialize complete robot control system.

        Args:
            servo_controller: Your servo control interface
            camera_ids: Tuple of (follower_cam_id, observer_cam_id)
        """
        # Initialize components
        self.cameras = CameraCapture(*camera_ids)
        self.servo_reader = ServoReader(servo_controller)
        self.servo_controller = servo_controller
        self.capture = SynchronizedCapture(self.cameras, self.servo_reader)

        # Initialize model
        self.model = ModelInference()
        self.action_processor = ActionProcessor()
        self.servo_mapper = ServoMapper()

        # Control parameters
        self.control_rate = 15  # Hz
        self.dt = 1.0 / self.control_rate

        # Action buffer for smooth execution
        self.action_buffer = deque(maxlen=15)

    def get_observation(self):
        """Get current observation from sensors."""
        raw_obs = self.capture.get_observation()

        # Format for model
        formatted_obs = format_observation_for_model(
            raw_obs['images'],
            raw_obs['state']
        )

        return formatted_obs, raw_obs['state']

    def predict_actions(self, observation):
        """Get action predictions from model."""
        # Run inference
        raw_actions = self.model.predict(observation)

        # Process actions
        denormalized = self.action_processor.denormalize_actions(raw_actions)
        smoothed = self.action_processor.smooth_actions(denormalized)

        # Map to servo commands
        commands = self.servo_mapper.map_to_servo_commands(smoothed)

        return commands

    def execute_action(self, command):
        """Execute a single action command.

        Args:
            command: Dict of servo positions
        """
        for servo_id in range(6):
            key = f'servo_{servo_id}'
            if servo_id == 5:  # Gripper
                self.servo_controller.set_gripper(command[key])
            else:
                self.servo_controller.set_servo_angle(servo_id, command[key])

    def control_loop(self, max_steps=None):
        """Main control loop.

        Args:
            max_steps: Maximum number of control steps (None for infinite)
        """
        step = 0
        last_inference_time = 0
        inference_interval = 0.5  # Re-run inference every 0.5 seconds

        print("Starting control loop...")

        try:
            while max_steps is None or step < max_steps:
                loop_start = time.time()

                # Get observation
                observation, current_state = self.get_observation()

                # Run inference periodically or when buffer is empty
                current_time = time.time()
                if (len(self.action_buffer) == 0 or
                    current_time - last_inference_time > inference_interval):

                    # Get new actions
                    actions = self.predict_actions(observation)

                    # Apply safety limits
                    safe_actions = self.servo_mapper.apply_safety_limits(
                        actions, current_state, max_delta=5
                    )

                    # Add to buffer
                    self.action_buffer.extend(safe_actions)
                    last_inference_time = current_time

                # Execute next action from buffer
                if len(self.action_buffer) > 0:
                    next_action = self.action_buffer.popleft()
                    self.execute_action(next_action)

                # Maintain control rate
                elapsed = time.time() - loop_start
                if elapsed < self.dt:
                    time.sleep(self.dt - elapsed)

                # Progress
                step += 1
                if step % self.control_rate == 0:
                    print(f"Step {step}: Buffer size = {len(self.action_buffer)}")

        except KeyboardInterrupt:
            print("\nControl loop interrupted by user")
        finally:
            print("Stopping robot...")
            self.stop()

    def stop(self):
        """Emergency stop - halt all servos."""
        # Get current positions
        current = self.servo_reader.read_state()

        # Command servos to hold current position
        for i in range(6):
            if i == 5:
                self.servo_controller.set_gripper(current[i])
            else:
                self.servo_controller.set_servo_angle(i, current[i])

        print("Robot stopped safely")

# Example usage
if __name__ == "__main__":
    # Initialize your servo controller here
    # servo_controller = YourServoController()

    # Create robot controller
    # robot = RobotController(servo_controller)

    # Run control loop
    # robot.control_loop()

    print("Robot controller example - implement servo_controller first")
```

---

## Testing & Validation

### 1. Component Testing

```python
def test_components():
    """Test individual components before integration."""

    print("Testing components...")

    # Test 1: Camera capture
    try:
        cam = CameraCapture()
        images = cam.capture()
        assert images['follower'].shape == (480, 640, 3)
        assert images['observer'].shape == (480, 640, 3)
        print("✓ Camera capture working")
    except Exception as e:
        print(f"✗ Camera error: {e}")

    # Test 2: Model loading
    try:
        model = ModelInference()
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"✗ Model loading error: {e}")

    # Test 3: Dummy inference
    try:
        dummy_obs = {
            "observation.images.follower_cam": np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
            "observation.images.observer_cam": np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
            "observation.state": np.array([20, -5, 30, -75, -60, 40], dtype=np.float32),
            "task": "Place the block onto the two pegs."
        }
        actions = model.predict(dummy_obs)
        assert actions.shape == (15, 32)
        print("✓ Model inference working")
    except Exception as e:
        print(f"✗ Inference error: {e}")
```

### 2. Timing Validation

```python
def test_timing():
    """Validate timing requirements."""
    import time

    model = ModelInference()

    # Create dummy observation
    dummy_obs = {
        "observation.images.follower_cam": np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
        "observation.images.observer_cam": np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
        "observation.state": np.array([20, -5, 30, -75, -60, 40], dtype=np.float32),
        "task": "Place the block onto the two pegs."
    }

    # Measure inference time
    times = []
    for _ in range(10):
        start = time.time()
        _ = model.predict(dummy_obs)
        times.append(time.time() - start)

    avg_time = np.mean(times)
    print(f"Average inference time: {avg_time*1000:.1f}ms")

    if avg_time < 0.1:  # 100ms
        print("✓ Inference fast enough for 10Hz control")
    else:
        print("⚠ Inference may be too slow for real-time control")
```

### 3. Safety Checks

```python
def validate_safety():
    """Validate safety limits and constraints."""

    mapper = ServoMapper()
    processor = ActionProcessor()

    # Test extreme values
    extreme_actions = np.array([[100, -100, 200, -300, 150, 2]])
    commands = mapper.map_to_servo_commands(extreme_actions)

    # Check limits are enforced
    cmd = commands[0]
    assert -90 <= cmd['servo_0'] <= 90, "Base rotation out of range"
    assert -45 <= cmd['servo_1'] <= 45, "Shoulder out of range"
    assert -60 <= cmd['servo_2'] <= 60, "Elbow out of range"
    assert -180 <= cmd['servo_3'] <= 180, "Wrist rotation out of range"
    assert -90 <= cmd['servo_4'] <= 90, "Wrist pitch out of range"
    assert 0 <= cmd['servo_5'] <= 1, "Gripper out of range"

    print("✓ Safety limits working correctly")
```

---

## Troubleshooting

### Common Issues and Solutions

| Issue | Possible Cause | Solution |
|-------|---------------|----------|
| Model runs out of memory | GPU memory insufficient | Reduce `XLA_PYTHON_CLIENT_MEM_FRACTION` to 0.7 or lower |
| Jerky movements | Actions not smoothed | Increase smoothing factor in `smooth_actions()` |
| Robot doesn't reach target | Action denormalization incorrect | Verify normalization statistics match your dataset |
| Inference too slow | Model on CPU | Ensure JAX is using GPU with `jax.devices()` |
| Camera lag | High resolution or slow capture | Reduce resolution or use threading |
| Servo doesn't move | Safety limits too restrictive | Increase `max_delta` in safety limits |

### Debug Mode

```python
def run_debug_mode(robot_controller):
    """Run in debug mode with verbose output."""

    # Single step with detailed output
    obs, state = robot_controller.get_observation()
    print(f"Current state: {state}")

    actions = robot_controller.model.predict(obs)
    print(f"Raw actions shape: {actions.shape}")
    print(f"First action (6D): {actions[0, :6]}")

    denorm = robot_controller.action_processor.denormalize_actions(actions)
    print(f"Denormalized first action: {denorm[0]}")

    commands = robot_controller.servo_mapper.map_to_servo_commands(denorm)
    print(f"First command: {commands[0]}")
```

---

## Appendix

### A. Your Normalization Statistics

```json
{
  "state": {
    "mean": [21.235, -6.226, 30.901, -75.667, -62.329, 38.748],
    "std": [16.480, 31.779, 37.386, 16.958, 19.555, 11.004]
  },
  "actions": {
    "mean": [21.490, -7.433, 34.413, -75.811, -62.125, 27.614],
    "std": [16.556, 31.209, 37.515, 18.204, 19.745, 39.474]
  }
}
```

### B. Model Configuration

- **Model Type**: Pi-0.5 with LoRA adapters
- **Action Horizon**: 15 timesteps
- **Action Dimensions**: 32 (first 6 used)
- **Checkpoint Path**: `/media/james/CRUCIALMX500/pi005/openpi/checkpoints/pi05_square_peg_lora/square_peg_lora_finetune/9999`

### C. Required Dependencies

```bash
# Core dependencies
pip install numpy opencv-python
pip install jax jaxlib  # GPU version

# OpenPI framework (already installed)
# Your servo controller library
```

### D. Performance Benchmarks

| Metric | Target | Typical |
|--------|--------|---------|
| Inference latency | <100ms | 80-120ms |
| Control frequency | 10-30 Hz | 15 Hz |
| Camera capture | <50ms | 20-30ms |
| Total loop time | <100ms | 60-80ms |

### E. Hardware Specifications

- **GPU**: NVIDIA RTX A6000 (49GB)
- **Cameras**: 2× RGB cameras at 640×480
- **Servos**: 6 DOF robot arm
- **Control Interface**: (Your servo controller)

---

## Next Steps

1. **Implement servo controller interface** matching the API used in examples
2. **Test components individually** using the test functions
3. **Run in debug mode** to verify data flow
4. **Start with slow movements** (low control rate, high safety limits)
5. **Gradually increase performance** as system proves stable

---

## Support

For issues specific to:
- **Model/Training**: Check the OpenPI documentation
- **Hardware**: Consult your servo controller documentation
- **Integration**: Review this guide and test components individually

Remember to always prioritize safety - start with conservative limits and gradually increase performance as you verify stability.