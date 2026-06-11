import torch

from vla_oat.object_centric.agent_extractors.heuristic import HeuristicAgentExtractor
from vla_oat.object_centric.mask_extractors.dummy import DummyMaskExtractor
from vla_oat.object_centric.oat_tokenizer import OATTokenizer
from vla_oat.object_centric.pooling import MaskAveragePooler


def test_oat_tokenizer_shapes():
    images = torch.zeros(2, 3, 224, 224)
    patch_tokens = torch.randn(2, 16, 8)
    tokenizer = OATTokenizer(
        mask_extractor=DummyMaskExtractor(num_masks=7),
        agent_extractor=HeuristicAgentExtractor(num_tokens=9),
        pooler=MaskAveragePooler(),
    )

    tokens = tokenizer.forward(images, patch_tokens)

    assert tokens.shape == (2, 16, 8)
