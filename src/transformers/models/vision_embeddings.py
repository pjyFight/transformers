"""Generic vision embedding blocks shared across vision backbones.

This module provides a small "interface-style" abstraction (in the Megatron-Core spirit):
separate the *what* (class/patch/position embedding composition) from the *where* (a specific
vision backbone like CLIP or Qwen3-VL). The concrete backbones can configure the behavior
via `mode` and lightweight parameters.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from ..utils import torch_int


class VisionEmbeddings(nn.Module):
    """
    A generalized embeddings block for vision backbones.

    Supported modes:
    - **"clip"**: Conv2d patch embedding + optional cls token + learned absolute 1D position embedding with
      optional bicubic interpolation (CLIP-style ViT).
    - **"qwen_grid"**: tokenized patch embedding (Conv3d projection on packed patches) + learned 2D grid position
      embedding with fast bilinear interpolation + merge-aware permutation (Qwen-VL style).
    """

    def __init__(
        self,
        *,
        mode: str,
        embed_dim: int,
        # CLIP-like
        image_size: Optional[int] = None,
        patch_size: Optional[int] = None,
        num_channels: Optional[int] = None,
        # Qwen-like
        num_position_embeddings: Optional[int] = None,
        spatial_merge_size: Optional[int] = None,
        patch_embed_cls: Optional[type[nn.Module]] = None,
        patch_embed_config: Optional[object] = None,
    ) -> None:
        super().__init__()

        self.mode = mode
        self.embed_dim = embed_dim

        if mode == "clip":
            if image_size is None or patch_size is None or num_channels is None:
                raise ValueError("For mode='clip', image_size/patch_size/num_channels must be provided.")

            self.image_size = image_size
            self.patch_size = patch_size

            self.class_embedding = nn.Parameter(torch.randn(self.embed_dim))

            self.patch_embedding = nn.Conv2d(
                in_channels=num_channels,
                out_channels=self.embed_dim,
                kernel_size=self.patch_size,
                stride=self.patch_size,
                bias=False,
            )

            self.num_patches = (self.image_size // self.patch_size) ** 2
            self.num_positions = self.num_patches + 1
            self.position_embedding = nn.Embedding(self.num_positions, self.embed_dim)
            self.register_buffer(
                "position_ids", torch.arange(self.num_positions).expand((1, -1)), persistent=False
            )

        elif mode == "qwen_grid":
            if num_position_embeddings is None or spatial_merge_size is None:
                raise ValueError("For mode='qwen_grid', num_position_embeddings/spatial_merge_size must be provided.")
            if patch_embed_cls is None or patch_embed_config is None:
                raise ValueError("For mode='qwen_grid', patch_embed_cls/patch_embed_config must be provided.")

            self.spatial_merge_size = int(spatial_merge_size)
            self.pos_embed = nn.Embedding(int(num_position_embeddings), embed_dim)
            self.num_grid_per_side = int(int(num_position_embeddings) ** 0.5)

            # Keep Qwen-style attribute name so downstream checkpoint conversion can be a simple prefix rewrite.
            self.patch_embed = patch_embed_cls(config=patch_embed_config)

        else:
            raise ValueError(f"Unknown VisionEmbeddings mode: {mode!r}")

    @classmethod
    def for_clip(cls, config) -> "VisionEmbeddings":
        # `config` is expected to be CLIPVisionConfig-like.
        return cls(
            mode="clip",
            embed_dim=config.hidden_size,
            image_size=config.image_size,
            patch_size=config.patch_size,
            num_channels=config.num_channels,
        )

    @classmethod
    def for_qwen3_vl(cls, config, *, patch_embed_cls: type[nn.Module]) -> "VisionEmbeddings":
        # `config` is expected to be Qwen3VLVisionConfig-like.
        return cls(
            mode="qwen_grid",
            embed_dim=config.hidden_size,
            num_position_embeddings=config.num_position_embeddings,
            spatial_merge_size=config.spatial_merge_size,
            patch_embed_cls=patch_embed_cls,
            patch_embed_config=config,
        )

    # ========== CLIP-style position interpolation ==========
    def interpolate_pos_encoding(self, embeddings: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """
        Interpolate learned 2D patch position embeddings to a new resolution (CLIP/DINO style).
        """
        if self.mode != "clip":
            raise ValueError("interpolate_pos_encoding is only available for mode='clip'.")

        num_patches = embeddings.shape[1] - 1
        position_embedding = self.position_embedding.weight.unsqueeze(0)
        num_positions = position_embedding.shape[1] - 1

        # always interpolate when tracing to ensure the exported model works for dynamic input shapes
        if not torch.jit.is_tracing() and num_patches == num_positions and height == width:
            return self.position_embedding(self.position_ids)

        class_pos_embed = position_embedding[:, :1]
        patch_pos_embed = position_embedding[:, 1:]
        dim = embeddings.shape[-1]

        new_height = height // self.patch_size
        new_width = width // self.patch_size

        sqrt_num_positions = torch_int(num_positions**0.5)
        patch_pos_embed = patch_pos_embed.reshape(1, sqrt_num_positions, sqrt_num_positions, dim)
        patch_pos_embed = patch_pos_embed.permute(0, 3, 1, 2)
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed, size=(new_height, new_width), mode="bicubic", align_corners=False
        )
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed, patch_pos_embed), dim=1)

    # ========== Qwen-style fast grid interpolation ==========
    def fast_pos_embed_interpolate(self, grid_thw: torch.Tensor) -> torch.Tensor:
        """
        Fast bilinear interpolation for learned 2D grid position embedding (Qwen-VL style).
        """
        if self.mode != "qwen_grid":
            raise ValueError("fast_pos_embed_interpolate is only available for mode='qwen_grid'.")

        grid_ts, grid_hs, grid_ws = grid_thw[:, 0], grid_thw[:, 1], grid_thw[:, 2]
        device = self.pos_embed.weight.device

        idx_list = [[] for _ in range(4)]
        weight_list = [[] for _ in range(4)]

        for t, h, w in zip(grid_ts, grid_hs, grid_ws):
            h_idxs = torch.linspace(0, self.num_grid_per_side - 1, int(h.item()))
            w_idxs = torch.linspace(0, self.num_grid_per_side - 1, int(w.item()))

            h_idxs_floor = h_idxs.int()
            w_idxs_floor = w_idxs.int()
            h_idxs_ceil = (h_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)
            w_idxs_ceil = (w_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)

            dh = h_idxs - h_idxs_floor
            dw = w_idxs - w_idxs_floor

            base_h = h_idxs_floor * self.num_grid_per_side
            base_h_ceil = h_idxs_ceil * self.num_grid_per_side

            indices = [
                (base_h[None].T + w_idxs_floor[None]).flatten(),
                (base_h[None].T + w_idxs_ceil[None]).flatten(),
                (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
                (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
            ]

            weights = [
                ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
                ((1 - dh)[None].T * dw[None]).flatten(),
                (dh[None].T * (1 - dw)[None]).flatten(),
                (dh[None].T * dw[None]).flatten(),
            ]

            for i in range(4):
                idx_list[i].extend(indices[i].tolist())
                weight_list[i].extend(weights[i].tolist())

        idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=device)
        weight_tensor = torch.tensor(weight_list, dtype=self.pos_embed.weight.dtype, device=device)
        pos_embeds = self.pos_embed(idx_tensor) * weight_tensor[:, :, None]
        patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]

        patch_pos_embeds = patch_pos_embeds.split([int(h.item()) * int(w.item()) for h, w in zip(grid_hs, grid_ws)])

        patch_pos_embeds_permute = []
        merge_size = self.spatial_merge_size
        for pos_embed, t, h, w in zip(patch_pos_embeds, grid_ts, grid_hs, grid_ws):
            t_i, h_i, w_i = int(t.item()), int(h.item()), int(w.item())
            pos_embed = pos_embed.repeat(t_i, 1)
            pos_embed = (
                pos_embed.view(t_i, h_i // merge_size, merge_size, w_i // merge_size, merge_size, -1)
                .permute(0, 1, 3, 2, 4, 5)
                .flatten(0, 4)
            )
            patch_pos_embeds_permute.append(pos_embed)
        return torch.cat(patch_pos_embeds_permute)

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        interpolate_pos_encoding: bool = False,
        grid_thw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.mode == "clip":
            pixel_values = inputs
            batch_size, _, height, width = pixel_values.shape
            if not interpolate_pos_encoding and (height != self.image_size or width != self.image_size):
                raise ValueError(
                    f"Input image size ({height}*{width}) doesn't match model ({self.image_size}*{self.image_size})."
                )

            target_dtype = self.patch_embedding.weight.dtype
            patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))  # [bs, dim, gh, gw]
            patch_embeds = patch_embeds.flatten(2).transpose(1, 2)  # [bs, gh*gw, dim]

            class_embeds = self.class_embedding.expand(batch_size, 1, -1)
            embeddings = torch.cat([class_embeds, patch_embeds], dim=1)

            if interpolate_pos_encoding:
                embeddings = embeddings + self.interpolate_pos_encoding(embeddings, height, width)
            else:
                embeddings = embeddings + self.position_embedding(self.position_ids)
            return embeddings

        # qwen_grid
        if grid_thw is None:
            raise ValueError("For mode='qwen_grid', grid_thw must be provided.")

        hidden_states = self.patch_embed(inputs)
        pos_embeds = self.fast_pos_embed_interpolate(grid_thw)
        return hidden_states + pos_embeds


__all__ = ["VisionEmbeddings"]

