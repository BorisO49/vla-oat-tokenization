from abc import ABC, abstractmethod
from typing import Any


class BaseSimulationEnv(ABC):
    """Common simulation interface for LIBERO, MetaWorld, or MuJoCo."""

    @abstractmethod
    def reset(self) -> dict[str, Any]:
        """Reset the environment and return an observation."""

    @abstractmethod
    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Run one environment step."""
