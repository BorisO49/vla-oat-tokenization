from abc import ABC, abstractmethod

import torch


class ObjectCentricTokenizer(ABC):
    """Interface for modules that reduce visual patch tokens."""

    @abstractmethod
    def forward(
        self,
        images: torch.Tensor,
        patch_tokens: torch.Tensor,
        robot_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return reduced object-centric and agent-centric visual tokens."""
