# Frozen TD3 pilot agent

`frozen-agent.mat` contains the retained standalone TD3 agent and its
provenance. The actor was trained through simulator interactions and
hindsight replay. It produces seven normalized joint increments per step from the
21-element observation. Evaluation uses the greedy actor in the shared
kinematic simulator.

This agent was retained at 44,860 simulator interactions. Its pilot audit
reached 7 of 12 goals with a stationary sphere in the workspace and 12 of
12 in each of the short, medium and matched distant-sphere banks. The
course comparison requires matched training and a separate 30-case test.
After reloading, the export reproduced all 707 greedy actions and the
episode outcomes across the 48 pilot cases. It has an empty replay buffer.

Use the team's saved scenario bank and its evaluation seed for frozen
evaluation:

```matlab
addpath(fullfile(pwd, "Scripts", "TD3"));
frozen = load(fullfile("Models", "TD3", "frozen-agent.mat"), "agent");
setup = TD3_Experiment(EnvironmentMode="diagnostic", Seed=seed);
env = createTD3EvaluationEnvironment(setup.env, Scenarios=scenarios, Seed=seed);
results = evaluateTD3Agent(env, frozen.agent, NumEpisodes=numel(scenarios), Seed=seed);
```

Here `scenarios` is the case bank and `seed` is its declared evaluation seed.
The export is for evaluation. Continuation uses the original run checkpoint
with its training state.
