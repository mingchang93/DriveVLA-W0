#!/usr/bin/env python3
"""Build ROSS-compatible two-image data from the bundled mock image.

The source is one 1600x1600 image. Two 1600x800 crops each produce 1250
Qwen3-VL image tokens, so the current/pre-1s pair totals 2500 image tokens.
The text prompt is repeated to approximate the companion 500-token budget.
"""

import argparse
import os
import pickle

import numpy as np
from PIL import Image


WINDOW = 12
PRE_SHIFT = 2
DEFAULT_PROMPT = "A moment frozen in the flow of time"


def anchor_back(sequence, shift):
    indices = [max(0, i - shift) for i in range(len(sequence))]
    return [sequence[i] for i in indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_image", required=True)
    parser.add_argument("--out_root", required=True)
    parser.add_argument("--num_scenes", type=int, default=64)
    parser.add_argument("--prompt_repeats", type=int, default=27)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    image_root = os.path.join(args.out_root, "images")
    os.makedirs(image_root, exist_ok=True)

    with Image.open(args.source_image) as source:
        source = source.convert("RGB")
        width, height = source.size
        if width != 1600 or height != 1600:
            raise ValueError(f"expected a 1600x1600 source, got {width}x{height}")
        crops = [
            source.crop((0, 0, width, height // 2)),
            source.crop((0, height // 2, width, height)),
            source.crop((0, 0, width, height // 2)).transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        ]

    image_paths = []
    for index, crop in enumerate(crops):
        path = os.path.join(image_root, f"frame_{index}.jpg")
        crop.save(path, quality=95)
        image_paths.append(path)

    frame_images = [image_paths[i % len(image_paths)] for i in range(WINDOW)]
    prompt = " ".join([DEFAULT_PROMPT] * args.prompt_repeats)
    prompts = [prompt] * WINDOW
    rng = np.random.default_rng(args.seed)

    scenes = []
    for scene_index in range(args.num_scenes):
        actions = rng.uniform(-1.0, 1.0, size=(WINDOW, 3)).astype(np.float32)
        scenes.append(
            {
                "token": f"ross_mock_{scene_index:04d}",
                "text": prompts,
                "image": frame_images,
                "action": actions,
                "pre_1s_text": anchor_back(prompts, PRE_SHIFT),
                "pre_1s_image": anchor_back(frame_images, PRE_SHIFT),
                "pre_1s_action": anchor_back(actions, PRE_SHIFT),
            }
        )

    sample = scenes[0]
    assert sample["pre_1s_image"] != sample["image"]
    for index in range(PRE_SHIFT, WINDOW):
        assert sample["pre_1s_image"][index] == sample["image"][index - PRE_SHIFT]
        assert np.array_equal(
            sample["pre_1s_action"][index],
            sample["action"][index - PRE_SHIFT],
        )

    pickle_path = os.path.join(args.out_root, "ross_mock.pkl")
    with open(pickle_path, "wb") as handle:
        pickle.dump(scenes, handle)

    print(f"wrote {len(scenes)} scenes -> {pickle_path}")
    print(f"images -> {image_root}")


if __name__ == "__main__":
    main()
