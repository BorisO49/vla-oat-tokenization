import torch


class DummyMaskExtractor:
    """Simple fixed masks for wiring tests before adding SAM or FT-Dinosaur."""

    def __init__(self, num_masks: int = 7):
        self.num_masks = num_masks

    def __call__(self, images: torch.Tensor, patch_tokens: torch.Tensor) -> torch.Tensor:
        batch_size, num_patches = patch_tokens.shape[:2]
        patch_ids = torch.arange(num_patches, device=patch_tokens.device)
        masks = []
        for mask_idx in range(self.num_masks):
            masks.append((patch_ids % self.num_masks) == mask_idx)
        masks = torch.stack(masks, dim=0)
        return masks[None].expand(batch_size, -1, -1)
