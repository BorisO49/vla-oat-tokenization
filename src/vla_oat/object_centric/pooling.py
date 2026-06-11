import torch


class MaskAveragePooler:
    """Average-pool patch tokens inside each object mask."""

    def __call__(self, patch_tokens: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        weights = masks.to(dtype=patch_tokens.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return torch.einsum("bnk,bkd->bnd", weights, patch_tokens)
