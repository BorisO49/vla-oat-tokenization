import torch

from vla_oat.object_centric.base import ObjectCentricTokenizer


class OATTokenizer(ObjectCentricTokenizer):
    """Object-agent-centric tokenizer inspired by OAT-VLA."""

    def __init__(self, mask_extractor, agent_extractor, pooler):
        self.mask_extractor = mask_extractor
        self.agent_extractor = agent_extractor
        self.pooler = pooler

    def forward(
        self,
        images: torch.Tensor,
        patch_tokens: torch.Tensor,
        robot_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        masks = self.mask_extractor(images, patch_tokens)
        object_tokens = self.pooler(patch_tokens, masks)
        agent_tokens = self.agent_extractor(images, patch_tokens, robot_state)
        return torch.cat([object_tokens, agent_tokens], dim=1)
