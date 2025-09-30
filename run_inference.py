#!/usr/bin/env python3
"""
Inference script for the fine-tuned Pi-0.5 LoRA model on square_peg dataset.
"""

import numpy as np
import jax
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config

def run_inference():
    """Run inference on the fine-tuned square_peg model."""

    # Load the fine-tuned model configuration
    config = _config.get_config("pi05_square_peg_lora")

    # Path to your fine-tuned checkpoint
    checkpoint_dir = "/media/james/CRUCIALMX500/pi005/openpi/checkpoints/pi05_square_peg_lora/square_peg_lora_finetune/9999"

    # Create the policy from the checkpoint
    print("Loading fine-tuned model from checkpoint...")
    policy = _policy_config.create_trained_policy(
        config,
        checkpoint_dir,
        default_prompt="Place the block onto the two pegs."
    )
    print("Model loaded successfully!")

    # Create a sample observation matching your dataset structure
    # This should match the format your square_peg dataset uses
    sample_observation = {
        "observation.images.follower_cam": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation.images.observer_cam": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation.state": np.random.rand(6).astype(np.float32),
        "task": "Place the block onto the two pegs.",
    }

    print("\nRunning inference on sample observation...")

    # Run inference
    output = policy.infer(sample_observation)

    # The output contains the actions key
    action = output.get("actions", output.get("action", None))

    if action is not None:
        print(f"\nPredicted action shape: {action.shape}")
        print(f"Predicted action (first 10 values): {action[:10]}")

    # Run multiple inferences to test consistency
    print("\n--- Running 5 inference steps ---")
    for i in range(5):
        # You can modify the observation here to simulate different states
        sample_observation["observation.state"] = np.random.rand(6).astype(np.float32)

        output = policy.infer(sample_observation)
        action = output.get("actions", output.get("action", None))
        if action is not None:
            print(f"Step {i+1}: Action mean={action.mean():.4f}, std={action.std():.4f}")

    return policy, action

def serve_model():
    """Serve the model as a websocket server for real-time inference."""
    import subprocess

    print("\nStarting websocket server for the fine-tuned model...")
    cmd = [
        "python", "scripts/serve_policy.py",
        "--policy.config", "pi05_square_peg_lora",
        "--policy.dir", "/media/james/CRUCIALMX500/pi005/openpi/checkpoints/pi05_square_peg_lora/square_peg_lora_finetune/9999",
        "--port", "8000",
        "--default-prompt", "Place the block onto the two pegs."
    ]

    print(f"Running command: {' '.join(cmd)}")
    subprocess.run(cmd)

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        # Run as websocket server
        serve_model()
    else:
        # Run single inference
        policy, action = run_inference()
        print("\n✅ Inference completed successfully!")
        print("\nTo serve the model as a websocket server, run:")
        print("  python run_inference.py serve")