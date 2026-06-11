from abc import ABC, abstractmethod

import torch


class AgentExtractor(ABC):
    """Selects high-resolution patch tokens near the robot end-effector."""

    @abstractmethod
    def __call__(
        self,
        images: torch.Tensor,
        patch_tokens: torch.Tensor,
        robot_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return agent-centric tokens."""
