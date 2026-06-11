from typing import Any

from vla_oat.policies.base_policy import BaseVLAPolicy


class Pi0Wrapper(BaseVLAPolicy):
    """Thin wrapper that will hide pi0-specific inference calls."""

    def __init__(self, model: Any):
        self.model = model

    def predict_action(self, observation: dict[str, Any], instruction: str) -> Any:
        raise NotImplementedError("Connect to pi0 inference here.")
