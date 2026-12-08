import math
import numpy as np
import torch
import torch.nn.functional as F


class GeometryTubeletMaskingPolicy:
    def __init__(
        self,
        mask_ratio,
        min_radius_degrees,
        max_radius_degrees,
        min_time_patches,
        max_time_patches,
    ):
        self.mask_ratio = float(mask_ratio)
        self.min_radius = float(min_radius_degrees)
        self.max_radius = float(max_radius_degrees)
        if not 0.0 < self.min_radius <= self.max_radius < 180.0:
            raise ValueError("geometry radii must satisfy 0 < min <= max < 180")
        self.min_time_patches = int(min_time_patches)
        self.max_time_patches = int(max_time_patches)
        if not 0.0 < self.mask_ratio < 1.0:
            raise ValueError("mask_ratio must be between zero and one")
        if not 1 <= self.min_time_patches <= self.max_time_patches:
            raise ValueError("time spans must satisfy 1 <= min <= max")

    @staticmethod
    def _coordinates(channel_coordinates, batch, channels):
        if channel_coordinates is None:
            raise ValueError("geometry_tubelet masking requires channel coordinates")
        coordinates = channel_coordinates.detach().float().cpu()
        if not torch.isfinite(coordinates).all():
            raise ValueError("channel coordinates must be finite")
        norms = coordinates.norm(dim=-1)
        if (norms <= 0).any():
            raise ValueError("channel coordinates must be nonzero")
        if coordinates.ndim == 2:
            if coordinates.shape != (channels, 3):
                raise ValueError(
                    "channel_coordinates must have shape [C,3] or [B,C,3]"
                )
            return F.normalize(coordinates, dim=-1).unsqueeze(0).expand(batch, -1, -1)
        if coordinates.shape != (batch, channels, 3):
            raise ValueError("channel_coordinates must have shape [C,3] or [B,C,3]")
        return F.normalize(coordinates, dim=-1)

    def _sample_one(self, spatial_distances, patches, target_count, rng):
        channels = spatial_distances.shape[0]
        target = np.zeros((channels, patches), dtype=np.bool_)
        max_attempts = channels * patches * 8

        for _ in range(max_attempts):
            remaining = target_count - int(target.sum())
            if remaining == 0:
                break
            center = int(rng.integers(0, channels))
            radius = math.radians(float(rng.uniform(self.min_radius, self.max_radius)))
            duration = int(rng.integers(
                self.min_time_patches,
                min(self.max_time_patches, patches) + 1,
            ))
            start = int(rng.integers(0, patches - duration + 1))
            stop = start + duration

            spatial_distance = spatial_distances[center]
            selected_channels = np.zeros(channels, dtype=np.bool_)
            selected_channels[:] = spatial_distance <= radius
            selected_channels[center] = True
            proposal = np.zeros_like(target)
            proposal[:, start:stop] = selected_channels[:, None]
            proposal &= ~target
            candidate_count = int(proposal.sum())
            if candidate_count == 0:
                continue

            if candidate_count > remaining:
                indices = np.argwhere(proposal)
                temporal_center = (start + stop - 1) / 2.0
                spatial_score = spatial_distance[indices[:, 0]] / max(radius, 1e-8)
                temporal_scale = max(duration / 2.0, 1.0)
                temporal_score = (
                    np.abs(indices[:, 1] - temporal_center) / temporal_scale
                )
                tie_break = rng.random(candidate_count) * 1e-6
                order = np.argsort(spatial_score + temporal_score + tie_break)
                keep = indices[order[:remaining]]
                proposal.fill(False)
                proposal[keep[:, 0], keep[:, 1]] = True

            target |= proposal
            if int(target.sum()) == target_count:
                break

        if int(target.sum()) != target_count:
            raise RuntimeError("geometry tubelet masking failed to reach target ratio")
        return target

    def __call__(
        self,
        batch_size,
        num_latents,
        num_patches,
        valid_token_mask,
        channel_coordinates=None,
        generator=None,
    ):
        batch, channels, patches = int(batch_size), int(num_latents), int(num_patches)
        if valid_token_mask.dtype != torch.bool or valid_token_mask.shape != (batch, channels, patches):
            raise ValueError("geometry masking requires a boolean [B,C,T] valid mask")
        if not valid_token_mask.all():
            raise ValueError("geometry masking requires the fixed valid pretraining grid")
        if self.min_time_patches > patches:
            raise ValueError("minimum tubelet time span exceeds the patch grid")
        coordinates = GeometryTubeletMaskingPolicy._coordinates(channel_coordinates, batch, channels)
        coordinate_array = coordinates.numpy()
        cosine = np.matmul(coordinate_array, coordinate_array.transpose(0, 2, 1))
        spatial_distances = np.arccos(np.clip(cosine, -1.0, 1.0))
        numpy_seed = int(torch.randint(
            0,
            torch.iinfo(torch.int64).max,
            (),
            generator=generator,
            dtype=torch.int64,
        ).item())
        rng = np.random.default_rng(numpy_seed)
        total = channels * patches
        target_count = round(total * self.mask_ratio)
        if not 0 < target_count < total:
            raise ValueError("mask_ratio leaves no context or target tokens")

        masks = []
        for batch_index in range(batch):
            masks.append(self._sample_one(spatial_distances[batch_index], patches, target_count, rng))

        target_mask = torch.from_numpy(np.stack(masks)).to(valid_token_mask.device)
        context_mask = valid_token_mask & ~target_mask
        return {
            "context_mask": context_mask,
            "target_mask": target_mask,
            "target_blocks": target_mask[:, None],
            "target_token_valid": torch.ones(batch, 1, target_count, dtype=torch.bool,
                                             device=valid_token_mask.device),
        }


def make_masks(batch, channels, patches, config, device, channel_coordinates=None):
    geometry = GeometryTubeletMaskingPolicy(
        config["mask_ratio"], config["min_radius_degrees"], config["max_radius_degrees"],
        config["min_time_patches"], config["max_time_patches"])
    valid = torch.ones(batch, channels, patches, dtype=torch.bool, device=device)
    return geometry(batch, channels, patches, valid, channel_coordinates)


def gather_targets(grid, blocks):
    batch, channels, patches, dim = grid.shape
    flat_blocks = blocks.flatten(2)
    count = int(flat_blocks.sum(dim=2).max())
    indices = torch.arange(channels * patches, device=grid.device)
    indices = indices.view(1, 1, -1).expand_as(flat_blocks)
    indices = indices.masked_fill(~flat_blocks, channels * patches)
    indices = indices.sort(dim=2).values[:, :, :count]
    grid = grid.flatten(1, 2)[:, None].expand(-1, blocks.shape[1], -1, -1)
    gathered = torch.gather(grid, 2, indices.unsqueeze(-1).expand(-1, -1, -1, dim))
    return gathered.reshape(batch, blocks.shape[1] * count, dim)


def gather_context(grid, context_mask):
    selected = grid.flatten(1, 2)[context_mask.flatten(1)]
    return selected.reshape(grid.shape[0], -1, grid.shape[-1])
