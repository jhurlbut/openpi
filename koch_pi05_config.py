#!/usr/bin/env python3
"""
Configuration for Koch robot with Pi-0.5 model integration.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, List

# ============================================================================
# ROBOT CONFIGURATION
# ============================================================================

@dataclass
class MotorConfig:
    """Configuration for a single motor."""
    id: int
    model: str  # e.g., "xl430-w250", "xl330-m288"
    operating_mode: str  # "position", "extended_position", "current_position"
    min_angle: float
    max_angle: float
    pid_p: Optional[int] = None
    pid_i: Optional[int] = None
    pid_d: Optional[int] = None


@dataclass
class CameraConfig:
    """Configuration for a camera."""
    id: int  # Camera index or device path
    width: int = 640
    height: int = 480
    fps: int = 30
    name: str = "camera"


@dataclass
class KochPi05Config:
    """Complete configuration for Koch robot with Pi-0.5."""

    # Motor configuration
    motors: Dict[str, MotorConfig] = field(default_factory=lambda: {
        "shoulder_pan": MotorConfig(
            id=1,
            model="xl430-w250",
            operating_mode="extended_position",
            min_angle=-90,
            max_angle=90
        ),
        "shoulder_lift": MotorConfig(
            id=2,
            model="xl430-w250",
            operating_mode="extended_position",
            min_angle=-45,
            max_angle=45
        ),
        "elbow_flex": MotorConfig(
            id=3,
            model="xl330-m288",
            operating_mode="extended_position",
            min_angle=-60,
            max_angle=60,
            pid_p=1500,
            pid_i=0,
            pid_d=600
        ),
        "wrist_flex": MotorConfig(
            id=4,
            model="xl330-m288",
            operating_mode="extended_position",
            min_angle=-180,
            max_angle=180
        ),
        "wrist_roll": MotorConfig(
            id=5,
            model="xl330-m288",
            operating_mode="extended_position",
            min_angle=-90,
            max_angle=90
        ),
        "gripper": MotorConfig(
            id=6,
            model="xl330-m288",
            operating_mode="current_position",
            min_angle=0,
            max_angle=1  # Normalized 0-1
        ),
    })

    # Camera configuration
    cameras: Dict[str, CameraConfig] = field(default_factory=lambda: {
        "follower": CameraConfig(id=0, name="follower_cam"),
        "observer": CameraConfig(id=1, name="observer_cam"),
    })

    # Serial port for motors
    motor_port: str = "/dev/ttyUSB0"

    # Control parameters
    control_rate: int = 15  # Hz
    inference_rate: float = 2.0  # Hz (run inference every 0.5s)
    action_horizon: int = 15  # Number of future actions predicted

    # Safety parameters
    max_relative_target: Optional[float] = 5.0  # Max degrees per step
    disable_torque_on_disconnect: bool = True

    # Model parameters
    checkpoint_path: str = "/media/james/CRUCIALMX500/pi005/openpi/checkpoints/pi05_square_peg_lora/square_peg_lora_finetune/9999"
    use_lora: bool = True
    model_device: str = "cuda"
    memory_fraction: float = 0.8

    # Task description
    default_task: str = "Place the block onto the two pegs."

    # Normalization statistics file
    norm_stats_path: Optional[str] = "/media/james/CRUCIALMX500/pi005/openpi/assets/pi05_square_peg/Jamesbass/square_peg/norm_stats.json"

    def to_dict(self):
        """Convert configuration to dictionary."""
        return {
            "motors": {
                name: {
                    "id": motor.id,
                    "model": motor.model,
                    "operating_mode": motor.operating_mode,
                    "limits": [motor.min_angle, motor.max_angle],
                    "pid": {
                        "p": motor.pid_p,
                        "i": motor.pid_i,
                        "d": motor.pid_d
                    } if motor.pid_p is not None else None
                }
                for name, motor in self.motors.items()
            },
            "cameras": {
                name: {
                    "id": cam.id,
                    "resolution": [cam.width, cam.height],
                    "fps": cam.fps
                }
                for name, cam in self.cameras.items()
            },
            "control": {
                "rate": self.control_rate,
                "inference_rate": self.inference_rate,
                "action_horizon": self.action_horizon,
                "max_relative_target": self.max_relative_target
            },
            "model": {
                "checkpoint": self.checkpoint_path,
                "use_lora": self.use_lora,
                "device": self.model_device,
                "memory_fraction": self.memory_fraction
            }
        }


# ============================================================================
# PRESET CONFIGURATIONS
# ============================================================================

def get_default_config():
    """Get default configuration for Koch robot with Pi-0.5."""
    return KochPi05Config()


def get_simulation_config():
    """Get configuration for simulation/testing without hardware."""
    config = KochPi05Config()
    config.motor_port = None  # No hardware connection
    config.cameras = {}  # Use dummy cameras
    config.control_rate = 10  # Slower for visualization
    return config


def get_high_precision_config():
    """Get configuration with higher precision control."""
    config = KochPi05Config()
    config.control_rate = 30  # Higher control rate
    config.inference_rate = 4.0  # More frequent inference
    config.max_relative_target = 2.0  # Smaller steps

    # Tune all PID values for tighter control
    for motor in config.motors.values():
        if motor.operating_mode == "extended_position":
            motor.pid_p = 2000
            motor.pid_i = 50
            motor.pid_d = 800

    return config


def load_config_from_file(filepath: str):
    """Load configuration from a JSON or YAML file."""
    import json
    from pathlib import Path

    path = Path(filepath)
    if path.suffix == '.json':
        with open(filepath, 'r') as f:
            data = json.load(f)
    elif path.suffix in ['.yaml', '.yml']:
        import yaml
        with open(filepath, 'r') as f:
            data = yaml.safe_load(f)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    # Create config from loaded data
    config = KochPi05Config()

    # Update motor configurations
    if 'motors' in data:
        for name, motor_data in data['motors'].items():
            if name in config.motors:
                motor = config.motors[name]
                motor.id = motor_data.get('id', motor.id)
                motor.model = motor_data.get('model', motor.model)
                motor.operating_mode = motor_data.get('operating_mode', motor.operating_mode)
                if 'limits' in motor_data:
                    motor.min_angle, motor.max_angle = motor_data['limits']
                if 'pid' in motor_data and motor_data['pid']:
                    motor.pid_p = motor_data['pid'].get('p')
                    motor.pid_i = motor_data['pid'].get('i')
                    motor.pid_d = motor_data['pid'].get('d')

    # Update other configurations
    if 'control' in data:
        config.control_rate = data['control'].get('rate', config.control_rate)
        config.inference_rate = data['control'].get('inference_rate', config.inference_rate)
        config.action_horizon = data['control'].get('action_horizon', config.action_horizon)
        config.max_relative_target = data['control'].get('max_relative_target', config.max_relative_target)

    if 'model' in data:
        config.checkpoint_path = data['model'].get('checkpoint', config.checkpoint_path)
        config.use_lora = data['model'].get('use_lora', config.use_lora)
        config.model_device = data['model'].get('device', config.model_device)
        config.memory_fraction = data['model'].get('memory_fraction', config.memory_fraction)

    return config


def save_config_to_file(config: KochPi05Config, filepath: str):
    """Save configuration to a JSON or YAML file."""
    import json
    from pathlib import Path

    data = config.to_dict()
    path = Path(filepath)

    if path.suffix == '.json':
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    elif path.suffix in ['.yaml', '.yml']:
        import yaml
        with open(filepath, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")


# ============================================================================
# MAIN (for testing)
# ============================================================================

if __name__ == "__main__":
    import json

    # Test configuration creation
    config = get_default_config()
    print("Default Configuration:")
    print(json.dumps(config.to_dict(), indent=2))

    # Save to file
    save_config_to_file(config, "koch_pi05_config.json")
    print("\nConfiguration saved to koch_pi05_config.json")

    # Test simulation config
    sim_config = get_simulation_config()
    print("\nSimulation Configuration:")
    print(f"Motor port: {sim_config.motor_port}")
    print(f"Control rate: {sim_config.control_rate} Hz")