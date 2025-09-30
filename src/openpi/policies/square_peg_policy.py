import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_square_peg_example() -> dict:
    """Creates a random input example for the Square Peg policy."""
    return {
        "observation.images.follower_cam": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation.images.observer_cam": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation.state": np.random.rand(6),
        "task": "Place the block onto the two pegs.",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class SquarePegInputs(transforms.DataTransformFn):
    # Determines which model will be used.
    model_type: _model.ModelType = _model.ModelType.PI05

    def __call__(self, data: dict) -> dict:
        # Get state from observation
        state = np.asarray(data["observation.state"])

        # Parse images to uint8 (H,W,C) format
        follower_image = _parse_image(data["observation.images.follower_cam"])
        observer_image = _parse_image(data["observation.images.observer_cam"])

        match self.model_type:
            case _model.ModelType.PI0 | _model.ModelType.PI05:
                # Pi-0.5 expects 3 images: base, left_wrist, right_wrist
                # We'll use follower as base, observer as left_wrist, and pad right_wrist
                names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
                images = (follower_image, observer_image, np.zeros_like(follower_image))
                image_masks = (np.True_, np.True_, np.False_)
            case _model.ModelType.PI0_FAST:
                names = ("base_0_rgb", "base_1_rgb", "wrist_0_rgb")
                images = (follower_image, np.zeros_like(follower_image), observer_image)
                image_masks = (np.True_, np.True_, np.True_)
            case _:
                raise ValueError(f"Unsupported model type: {self.model_type}")

        inputs = {
            "state": state,
            "image": dict(zip(names, images, strict=True)),
            "image_mask": dict(zip(names, image_masks, strict=True)),
        }

        # Add actions if present (for training)
        if "action" in data:
            inputs["actions"] = np.asarray(data["action"])
        elif "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])

        # Add task/prompt
        if "task" in data:
            prompt = data["task"]
            if isinstance(prompt, bytes):
                prompt = prompt.decode("utf-8")
            inputs["prompt"] = prompt
        elif "prompt" in data:
            prompt = data["prompt"]
            if isinstance(prompt, bytes):
                prompt = prompt.decode("utf-8")
            inputs["prompt"] = prompt
        else:
            # Default prompt for square peg task
            inputs["prompt"] = "Place the block onto the two pegs."

        return inputs


@dataclasses.dataclass(frozen=True)
class SquarePegOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        # Return actions - model will handle padding to correct dimensions
        actions = np.asarray(data["actions"])
        return {"actions": actions}