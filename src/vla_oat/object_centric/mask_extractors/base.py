from abc import ABC, abstractmethod

import torch


class MaskExtractor(ABC):
    """Produces object masks over visual patch tokens."""

    @abstractmethod
    def __call__(self, images: torch.Tensor, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Return masks with shape batch x objects x patches."""
