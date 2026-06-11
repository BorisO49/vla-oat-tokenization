import torch


class HeuristicAgentExtractor:
    """Select the last few patch tokens as a placeholder gripper region."""

    def __init__(self, num_tokens: int = 9):
        self.num_tokens = num_tokens

    def __call__(
        self,
        images: torch.Tensor,
        patch_tokens: torch.Tensor,
        robot_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return patch_tokens[:, -self.num_tokens :, :]
