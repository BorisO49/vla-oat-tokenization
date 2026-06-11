from abc import ABC, abstractmethod
from typing import Any


class BaseVLAPolicy(ABC):
    """Common policy interface used by evaluation and training code."""

    @abstractmethod
    def predict_action(self, observation: dict[str, Any], instruction: str) -> Any:
        """Predict an action for one observation and language instruction."""
