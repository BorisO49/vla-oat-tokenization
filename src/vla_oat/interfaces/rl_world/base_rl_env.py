from vla_oat.interfaces.simulation.base_env import BaseSimulationEnv


class BaseRLWorldEnv(BaseSimulationEnv):
    """Simulation interface with rewards for optional online RL fine-tuning."""

