# VLA OAT Tokenization

Research code for testing object-agent-centric visual tokenization with VLA policies such as SmolVLA and pi0.

The main idea is to keep the object-centric tokenizer independent from any single policy:

```text
image -> VLA vision encoder -> patch tokens -> object/agent tokenizer -> reduced visual tokens -> action model
```

## Planned Modules

- `policies/`: wrappers and adapters for SmolVLA and pi0.
- `object_centric/`: OAT-style object and agent tokenization.
- `interfaces/simulation/`: environment interfaces for simulated evaluation.
- `interfaces/rl_world/`: optional online RL interfaces.
- `training/`: behavior cloning and RL fine-tuning entry points.
- `evaluation/`: success-rate, speed, memory, and token visualizations.

## Research Questions

- Can OAT-style token reduction be plugged into SmolVLA and pi0 without changing their action heads?
- How many visual tokens are needed for reliable manipulation?
- Does object-agent-centric tokenization reduce training cost, memory, or improve robustness?
