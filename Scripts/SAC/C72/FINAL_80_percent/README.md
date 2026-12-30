# C72 - Frozen SAC Policy

## Results

- Best validation success: 80% (48/60).
- Selected checkpoint: 240046 interactions.
- Total training budget: 300000 interactions.
- Final checkpoint validation: 75%.
- Training duration: 157.1 minutes.
- Training seed: 2026.
- Validation seed: 2028.
- Official test seed: 2027 (not evaluated).

## Load the frozen policy

From the repository root in MATLAB:

```matlab
addpath("Scripts/SAC/C72");
addpath("Scripts/SAC/C72/FINAL_80_percent");
policy = loadC72Policy();
```

## Policy inference

```matlab
action = getC72Action(policy,obs,state);
```

Inputs are the native 21-dimensional observation and
current environment state. The wrapper appends nine
directional features and applies frozen normalization.

Output: seven normalized joint commands in [-1,1].

## Official evaluation

```matlab
finalTestC72()
```

This evaluates the frozen policy using the shared
environment and the TD3-matched evaluation procedure.

## Interactive visualization

```matlab
watchFrozenC72()
```

## Implementation

C72 implements SAC explicitly in MATLAB, including
twin critics, stochastic actor, automatic entropy
adjustment, analytical gradients and Adam optimization.

Training uses the TD3-matched observation space,
reward, curriculum and augmented replay methodology.

No pretrained weights or expert demonstrations were used.

## Files

- frozen_policy.mat: designated Progress 4 policy.
- SHA256.txt: frozen policy checksum.
- loadC72Policy.m: policy loader.
- getC72Action.m: deterministic inference.
- finalTestC72.m: official evaluation.
- rolloutC72Final.m: evaluation metrics.
- TrainingEvidence/: configuration, logs and results.
- ../SAC72.m: mathematical SAC implementation.
- ../SAC72Learner.m: learner and optimizer.
- ../trainC72.m: complete training pipeline.

The 80% result is validation performance, not official
unseen test performance. No further training is required.
