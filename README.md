# Franka Panda RL

MATLAB R2025b kinematic obstacle-avoidance environment using `rlFunctionEnv`.
Requires Reinforcement Learning Toolbox, Robotics System Toolbox, Deep Learning
Toolbox, and the Franka Panda model data used by `loadrobot`.

## Create an environment

From the repository root:

```matlab
rng(2026,'twister');
environmentMode = "training";  % Randomized feasible scenarios
run('Scripts/create_rl_environment.m');
obsInfo = getObservationInfo(env);  % 21-by-1
actInfo = getActionInfo(env);       % 7-by-1, bounds [-1,1]
obs = reset(env);
[nextObs,reward,isDone] = step(env,zeros(7,1));
state = env.Info;
```

`environmentMode="diagnostic"` selects the fixed ready pose, fixed target and
distant sphere. This is also the default when the variable is absent. Both modes
use the same normalized interface and reward. No saved agent, checkpoint,
validation bank or results directory is needed. Construct compatible agents from
`obsInfo` and `actInfo`; agent selection and training are separate concerns.

Observations contain normalized joints (1–7), target error / 0.10 m (8–10), sphere
center / 3 m (11–13), radius / 0.10 m (14), and seven grouped surface clearances /
0.20 m saturated at one (15–21). Actions map to increments `0.01*action` radians.
See [environment design](docs/Environment-Design.md) for exact rewards, collision
semantics, randomized settings and compatibility.

## Manual validation

```matlab
run('tests/testStepFunction.m');        % Explicit legacy core regression cases
trainingEnvironmentTestOptions = struct('nResets',5,'seed',314159);
run('tests/testTrainingEnvironment.m'); % Standard interface and legacy parity
```

Scenario diagnostics, reliability checks and sampling visualization are described
in the design notes. Updated tests require a manual MATLAB run; source inspection
alone does not establish a pass.

For optional episode playback, add `Scripts/Visualization` to the path and use
`pandaEpisodeViewer`; its help shows how to pack `env.Info` into physical states.
The viewer takes 19 physical values, not the 21 policy observations.

Historical SAC experiments remain available separately through the
[SAC workflow](docs/SAC-Workflow.md). Artifact-dependent policy regressions require
external checkpoints recorded in [provenance](docs/SAC_Checkpoint_Provenance.json).
Bulk training outputs remain local and ignored by Git.

## Repository organization

- `+environment/+main`: general reset, retry and step callbacks.
- `+environment/+scenario`: scenario settings, IK goals, RRT feasibility and sampling inspection.
- `+environment/+curriculum`: reusable path-guided scenario/start selection.
- `+sac/+training`, `+sac/+evaluation`, `+sac/+legacy`: SAC training support,
  fixed experimental benchmarks and preserved historical approaches.
- `+collision`, `+kinematics`: shared physical utilities.
- `Scripts`, `tests`, `docs`: entry points, regression checks and documentation.

Each implementation has one authoritative source file. The root of `+environment`
contains only its three subpackages; SAC controllers and historical research code
live under `+sac`. Historical API aliases and forwarding classes are not maintained.
See the [C16 loading notes](docs/Environment-Design.md#package-layout-and-c16-loading).
Both training-results directories remain local and ignored. The shared initialization
scripts stay directly in `Scripts`. The other entry points use ordinary subfolders:

```text
Scripts/
  create_rl_environment.m
  robot_setup.m
  SAC/SAC_Environment.m
  SAC/SAC_Experiment.m
  Diagnostics/diagnoseC13LinkClearanceObservations.m
  Diagnostics/diagnoseC14PolicyBehavior.m
  Visualization/pandaEpisodeViewer.m
```

From the repository root, add only the ordinary folders needed for your task:

```matlab
addpath(pwd,fullfile(pwd,'Scripts'));
addpath(fullfile(pwd,'Scripts','SAC')); % SAC_Experiment / SAC_Environment
addpath(fullfile(pwd,'Scripts','Diagnostics')); % Optional diagnostics
addpath(fullfile(pwd,'Scripts','Visualization')); % Optional viewer
```

Function names and arguments are unchanged. Do not add `+environment`, `+sac` or
other package directories directly to the path. SAC selective-loading checks remain
pending after relocation; no forwarding files are retained at the old script paths.
