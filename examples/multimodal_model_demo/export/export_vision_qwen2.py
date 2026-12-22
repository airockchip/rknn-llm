# SPDX-License-Identifier: Apache-2.0
"""Export a Qwen2-VL vision encoder with a fixed input grid."""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen2VLForConditionalGeneration


class Qwen2Vision(torch.nn.Module):
    def __init__(self, visual, grid, batch, rotary, lengths):
        super().__init__()
        self.visual = visual
        self.grid = grid
        self.pad_frames = grid[0] * 2 - batch
        # Transformers takes the cosine and sine of the duplicated angles.
        angles = torch.cat((rotary, rotary), dim=-1)
        self.register_buffer("cos", angles.cos())
        self.register_buffer("sin", angles.sin())
        self.register_buffer("cu_seqlens", lengths)

    def forward(self, pixel):
        # Qwen2-VL merges 2 consecutive frames and 2x2 groups of 14x14 patches.
        if self.pad_frames:
            pixel = torch.cat((pixel, pixel[-1:]), dim=0)
        t, h, w = self.grid
        patches = pixel.reshape(t, 2, 3, h // 2, 2, 14, w // 2, 2, 14)
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        hidden = self.visual.patch_embed(patches.reshape(t * h * w, 3 * 2 * 14 * 14))
        for block in self.visual.blocks:
            hidden = block(hidden, cu_seqlens=self.cu_seqlens,
                           position_embeddings=(self.cos, self.sin))
        return self.visual.merger(hidden)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--batch", type=int, default=1, help="Number of input frames")
    parser.add_argument("--height", type=int, default=392)
    parser.add_argument("--width", type=int, default=392)
    parser.add_argument("--savepath", type=Path, default=Path("onnx/qwen2-vl-vision.onnx"))
    parser.add_argument("--step", type=int, choices=(0, 1),
                        help="Optional two-step export. 1 saves grid data and 0 loads it.")
    args = parser.parse_args()
    if min(args.height, args.width, args.batch) < 1 or args.height % 28 or args.width % 28:
        parser.error("Use a positive batch size and image dimensions divisible by 28.")

    visual = Qwen2VLForConditionalGeneration.from_pretrained(
        args.path, dtype=torch.float32, attn_implementation="eager"
    ).model.visual.eval()
    grid = ((args.batch + 1) // 2, args.height // 14, args.width // 14)
    t, h, w = grid
    rotary = visual.rot_pos_emb(torch.tensor([grid]))
    lengths = torch.arange(t + 1, dtype=torch.int32) * (h * w)
    if args.step == 1:
        np.save("rotary_pos_emb.npy", rotary.numpy())
        np.save("cu_seqlens.npy", lengths.numpy())
        return
    if args.step == 0:
        try:
            cached_rotary = torch.from_numpy(np.load("rotary_pos_emb.npy"))
            cached_lengths = torch.from_numpy(np.load("cu_seqlens.npy"))
        except (OSError, ValueError) as error:
            parser.error(f"Cannot load the cached grid. Run step 1 first. {error}")
        if not (torch.equal(cached_rotary, rotary) and torch.equal(cached_lengths, lengths)):
            parser.error("The cached grid does not match the model or input size. Repeat step 1.")
        rotary, lengths = cached_rotary, cached_lengths

    encoder = Qwen2Vision(visual, grid, args.batch, rotary, lengths).eval()
    pixel = torch.randn(args.batch, 3, args.height, args.width)
    args.savepath.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(encoder, pixel, str(args.savepath), input_names=["pixel"],
                      output_names=["image_embeddings"], opset_version=18)
    print(f"Saved {args.savepath}")


if __name__ == "__main__":
    main()
