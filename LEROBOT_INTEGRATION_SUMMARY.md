# LeRobot Integration with OpenPI Pi-0.5 Model

## Overview

This integration enables using your fine-tuned OpenPI Pi-0.5 model with LeRobot's robust hardware control infrastructure for the Koch robot configuration. The implementation provides a bridge between OpenPI's JAX-based inference and LeRobot's PyTorch/hardware ecosystem.

## Architecture

### Key Components

1. **OpenPI-LeRobot Adapter** (`openpi_lerobot_adapter.py`)
   - Wraps OpenPI's JAX model in a LeRobot-compatible interface
   - Handles tensor conversions between JAX and PyTorch/NumPy
   - Manages 15-step action horizon with buffering
   - Maps 6 DOF outputs to Koch robot motors

2. **Configuration System** (`koch_pi05_config.py`)
   - Defines motor configurations and limits
   - Camera setup for dual-camera observation
   - Control parameters (15Hz control, 2Hz inference)
   - Safety limits and PID tuning

3. **Execution Script** (`run_pi05_koch.py`)
   - Main entry point for robot control
   - Supports multiple modes: simulation, calibration, demo
   - Hardware validation and error handling
   - Flexible configuration options

4. **Test Suite** (`test_pi05_integration.py`)
   - Unit tests for all components
   - Integration tests without hardware
   - Performance benchmarking

## Quick Start

### 1. Test Without Hardware

```bash
# Run in simulation mode
python run_pi05_koch.py --simulation

# Run integration tests
python test_pi05_integration.py --all
```

### 2. Run with Koch Robot

```bash
# Basic execution with default settings
python run_pi05_koch.py

# With custom serial port
python run_pi05_koch.py --port /dev/ttyUSB1

# Run calibration first
python run_pi05_koch.py --calibrate

# High precision mode
python run_pi05_koch.py --high-precision
```

### 3. Custom Configuration

Create a custom configuration file:
```json
{
  "motors": {
    "shoulder_pan": {
      "id": 1,
      "limits": [-90, 90],
      "pid": {"p": 2000, "i": 50, "d": 800}
    }
  },
  "control": {
    "rate": 30,
    "inference_rate": 4.0
  }
}
```

Use it:
```bash
python run_pi05_koch.py --config my_config.json
```

## Integration Details

### Data Flow

1. **Observation Pipeline**:
   ```
   Cameras → OpenCV/LeRobot → RGB Images (640×480)
   Motors → Dynamixel Bus → 6 DOF State
   → Format for OpenPI → Normalize
   ```

2. **Inference Pipeline**:
   ```
   OpenPI Model → 15×32 Actions → Extract 6 DOF
   → Denormalize → Apply Safety Limits → Action Buffer
   ```

3. **Control Loop** (15 Hz):
   ```
   while running:
       get_observation()
       if buffer_empty or timeout:
           predict_actions()  # Returns 15 timesteps
           buffer.extend(actions)
       action = buffer.pop()
       send_to_motors(action)
       maintain_rate(15Hz)
   ```

### Motor Mapping

| Index | LeRobot Name    | Range       | Mode              |
|-------|----------------|-------------|-------------------|
| 0     | shoulder_pan   | ±90°        | Extended Position |
| 1     | shoulder_lift  | ±45°        | Extended Position |
| 2     | elbow_flex     | ±60°        | Extended Position |
| 3     | wrist_flex     | ±180°       | Extended Position |
| 4     | wrist_roll     | ±90°        | Extended Position |
| 5     | gripper        | 0-1 (norm)  | Current Position  |

### Camera Configuration

- **Follower Camera**: Index 0, observes workspace
- **Observer Camera**: Index 1, provides side view
- Resolution: 640×480 @ 30 FPS
- Format: RGB (converted from BGR if using OpenCV)

## Performance Considerations

### Memory Management
- Set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.8` for JAX
- Model requires ~22.5GB with LoRA, ~50GB without
- Use `--device cpu` if GPU memory limited

### Timing
- Control loop: 15 Hz (66.7ms per step)
- Inference: 2 Hz (every 500ms)
- Action horizon: 15 steps (1 second lookahead)
- Typical inference time: 200-400ms on GPU

### Safety Features
- Motor position limits enforced
- Maximum relative movement per step (5°)
- Gripper current limiting
- Emergency stop on Ctrl+C
- Torque disabled on disconnect

## Troubleshooting

### Common Issues

1. **Import Errors**:
   ```bash
   # Ensure OpenPI is in path
   export PYTHONPATH=/path/to/openpi:$PYTHONPATH
   ```

2. **CUDA Out of Memory**:
   ```bash
   # Reduce memory usage
   export XLA_PYTHON_CLIENT_MEM_FRACTION=0.5
   python run_pi05_koch.py --device cpu
   ```

3. **Motor Connection Failed**:
   ```bash
   # Check port and permissions
   ls -la /dev/ttyUSB*
   sudo chmod 666 /dev/ttyUSB0
   ```

4. **Camera Not Found**:
   ```bash
   # Test cameras separately
   python -c "import cv2; print(cv2.VideoCapture(0).isOpened())"
   ```

## Advanced Usage

### Using with LeRobot Directly

If you have LeRobot installed, you can use the adapter as a policy:

```python
from openpi_lerobot_adapter import OpenPILeRobotAdapter
from lerobot.robots import make_robot_from_config

# Create robot
robot = make_robot_from_config(your_config)
robot.connect()

# Create adapter as policy
policy = OpenPILeRobotAdapter(
    checkpoint_path="path/to/checkpoint",
    motor_port=robot.port
)

# Run control loop
while True:
    obs = robot.get_observation()
    # Format observation for policy
    formatted_obs = {
        "observation.images.follower_cam": obs["follower_cam"],
        "observation.images.observer_cam": obs["observer_cam"],
        "observation.state": obs["state"],
        "task": "Your task description"
    }
    actions = policy.predict_actions(formatted_obs)
    robot.send_action(actions[0])
```

### Custom Action Processing

```python
class CustomAdapter(OpenPILeRobotAdapter):
    def predict_actions(self, observation):
        # Get base predictions
        actions = super().predict_actions(observation)

        # Apply custom processing
        actions = self.smooth_actions(actions)
        actions = self.apply_constraints(actions)

        return actions
```

## Files Created

1. **openpi_lerobot_adapter.py** - Main adapter implementation
2. **koch_pi05_config.py** - Configuration management
3. **run_pi05_koch.py** - Execution script
4. **test_pi05_integration.py** - Test suite
5. **LEROBOT_INTEGRATION_SUMMARY.md** - This documentation

## Next Steps

1. **Hardware Setup**:
   - Connect Koch robot via USB
   - Position cameras for optimal views
   - Run calibration sequence

2. **Fine-Tuning**:
   - Adjust PID gains for your motors
   - Tune inference/control rates
   - Customize safety limits

3. **Task-Specific Adaptation**:
   - Modify task prompts
   - Add task-specific safety checks
   - Implement success detection

## References

- [OpenPI Repository](https://github.com/Physical-Intelligence/openpi)
- [LeRobot Repository](https://github.com/huggingface/lerobot)
- [Koch Robot Hardware](https://github.com/AlexanderKoch-Koch/low_cost_robot)

## Support

For issues or questions:
- OpenPI: Check the OpenPI GitHub issues
- LeRobot: Consult LeRobot documentation
- Integration: Review test outputs and logs

---

*Integration developed for fine-tuned Pi-0.5 model on square peg task*