from typing import Any

from vla_oat.policies.base_policy import BaseVLAPolicy


class SmolVLAWrapper(BaseVLAPolicy):
    """Thin wrapper that will hide LeRobot-specific SmolVLA calls."""

    def __init__(self, model: Any):
        self.model = model

    def predict_action(self, observation: dict[str, Any], instruction: str) -> Any:
        raise NotImplementedError("Connect to LeRobot SmolVLA inference here.")
