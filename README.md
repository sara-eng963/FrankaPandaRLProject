# Franka Panda RL

## Project Overview

Autonomous reaching and obstacle avoidance with reinforcement learning on a
seven-DoF Franka Emika Panda robot, using MATLAB-based kinematic simulation.

The shared `rlFunctionEnv` environment is algorithm-independent. Individual SAC
experiments, curricula and historical research are maintained separately; they
are not prerequisites for using the shared environment.

## Requirements

- MATLAB R2025b.
- Reinforcement Learning Toolbox: `rlFunctionEnv` and RL specifications/agents.
- Robotics System Toolbox: robot kinematics, collision geometry, IK and manipulator RRT.
- Deep Learning Toolbox: agent networks and SAC workflows.
- Panda model data available to `loadrobot("frankaEmikaPanda",DataFormat="row")`.

Git is needed to clone/manage the source.

## Quick Start

For the TD3-only workflow, use the
[standalone training entry point](#standalone-td3-obstacle-avoidance) on the
`TD3` branch.

Clone the main branch in a terminal:

```sh
git clone --branch main https://github.com/sara-eng963/FrankaPandaRLProject.git
cd FrankaPandaRLProject
```

Open MATLAB in that repository directory:

```matlab
addpath(pwd,fullfile(pwd,'Scripts'));
rng(2026,'twister');                 % Seed before constructor validation
environmentMode = "training";      % Randomized feasible scenarios
run('Scripts/create_rl_environment.m');

obsInfo = getObservationInfo(env);   % 21-by-1
actInfo = getActionInfo(env);        % 7-by-1, bounds [-1,1]
obs = reset(env);
[nextObs,reward,isDone] = step(env,zeros(7,1));
state = env.Info;
```

For the fixed diagnostic fixture, recreate the environment with:

```matlab
environmentMode = "diagnostic";
run('Scripts/create_rl_environment.m');
obs = reset(env);
```

Diagnostic mode is the default if `environmentMode` is absent. It uses the ready
pose, a fixed target and a distant sphere; both modes use the same normalized
interface and reward. Construction itself performs a validation reset/step.

## Environment Design

| Specification | Shared environment |
|---|---|
| Robot | Franka Emika Panda; seven controlled arm joints; fingers fixed at 0.04 m |
| Simulation | Kinematic joint-increment transitions |
| Configured sample time | 0.05 s |
| Episode horizon | 400 steps |
| Maximum increment | 0.01 rad per joint per step |
| Target tolerance | 0.02 m |
| Obstacle | One static sphere; randomized radius 0.03–0.06 m |
| Observation / action | 21-by-1 / 7-by-1; action bounds [-1,1] |

Observations contain joint-limit-normalized joints (1–7), target error / 0.10 m
(8–10), sphere center / 3 m (11–13), radius / 0.10 m (14), and seven grouped
physical link clearances / 0.20 m saturated at one (15–21). Cartesian observations
are scaled without clipping and are not necessarily bounded by [-1,1].

Actions map to `0.01*action` rad. Reward combines target progress (weight 20), a
0.01 step cost, success/failure bonuses or penalties of 10, joint-limit proximity
shaping and all-body obstacle-clearance shaping. Invalid actions, hard joint-limit
violations and collisions terminate with rejection of the candidate pose. Success
or the step horizon also terminates an episode; success takes precedence.

IK and RRT validate generated scenarios and feasible routes; they do not generate
the agent's actions. See [Environment Design](docs/Environment-Design.md) for exact
[reward equations and terminal rules](docs/Environment-Design.md#reward-and-termination),
normalization, caching, workspace constraints and reset algorithms.

## Agent Development

Create the shared environment and use its `obsInfo` and `actInfo` to construct your
agent. No SAC agent, checkpoint, validation bank or training result is required.
The environment already performs observation normalization, action scaling and
reward shaping: additional adapters must not repeat these operations. Algorithm,
network architecture, hyperparameters and training strategy belong to each agent's
implementation; the environment does not prescribe them.

## Repository Structure

```text
+environment/
  +main/          Core reset, retries and step
  +scenario/      Scenario settings, IK/RRT and sampling inspection
  +curriculum/    Optional reusable path-guided utilities
+collision/       Physical collision queries and clearance utilities
+kinematics/      Shared transforms
+sac/
  +training/      SAC controllers, tracker and reset adapter
  +evaluation/    SAC policy evaluation and fixed benchmarks
  +legacy/        Preserved experimental approaches
Scripts/
  create_rl_environment.m
  robot_setup.m
  SAC/            SAC entry points
  Diagnostics/    Policy/clearance diagnostics
  Visualization/  Standalone episode viewer
tests/           Regression and validation scripts
docs/            Technical design, SAC workflow and provenance
```

Add the repository root to resolve packages; add ordinary script subfolders only
when needed. Do not add `+environment`, `+sac` or other package folders directly to
the MATLAB path. Historical API wrappers and compatibility subclasses are absent.

## Validation

The following results were reported by the maintainer after reorganization and
before the merge into `main`. They were not rerun during this documentation revision
or independently after the merge.

| Check | Reported result |
|---|---|
| Basic environment | PASS; finite observations/reward; 21/7 dimensions and normalized action bounds |
| `testStepFunction` | PASS, including a 30-episode batch randomized-reset fixture |
| `testTrainingEnvironment` | PASS; 5 resets, seed 314159; scaling, rewards, cache, rejection, terminal precedence and legacy parity |
| `testEnvironment` | Assertions PASS; 1/3 raw scenario attempts accepted, 2 correctly rejected during obstacle generation |
| `testResetReliability` | 20/20 requested resets succeeded; no exhaustion; retries recovered 7 rejected complete-scenario attempts |
| C16 `final.mat` | Selective agent load, 21/7 interface, full 100,000-experience replay, valid actions and one shared-environment step verified |

Reproduce the principal tests manually from the repository root:

```matlab
run('tests/testStepFunction.m');
trainingEnvironmentTestOptions = struct('nResets',5,'seed',314159);
run('tests/testTrainingEnvironment.m');
environmentDiagnosticOptions = struct('nEpisodes',3,'seed',314159, ...
    'obstacleSamplingMode',"mixed",'doVisualize',false);
run('tests/testEnvironment.m');
resetReliabilityOptions = struct('nResets',20,'maxScenarioAttempts',10, ...
    'seed',314159,'obstacleSamplingMode',"mixed");
run('tests/testResetReliability.m');
```

See the [validation record](docs/Environment-Design.md#confirmed-runtime-validation)
for timings, attempt counts, the seeded smoke reward and evidence limits. These
samples do not guarantee universal reset reliability. C16 full-session restoration,
optimizer-state equivalence, uninterrupted continuation, benchmark equivalence and
other checkpoints have not been verified by these checks.

## SAC Experiments

SAC research uses separate task distributions and historical configurations; its
settings must not be confused with the shared environment defaults. To access the
entry points, add `Scripts/SAC` to the path. See the [SAC workflow](docs/SAC-Workflow.md)
for evaluation, explicit training and curriculum definitions.

Bulk agents, checkpoints and training outputs remain local in `Training Results/`
and `Training_Results/`; both directories are excluded from Git.

## Standalone TD3 obstacle avoidance

Use this training entry point on the `TD3` branch for the RL-only controller.

```matlab
addpath(fullfile(pwd, "Scripts", "TD3"));
output = fullfile(pwd, "Training_Results", "TD3", "Standalone_FirstRun");
mkdir(output);
report = trainTD3Standalone(OutputDirectory=output, Seed=5601);
```

The actor reads the standard 21 observations and supplies all seven normalized
joint increments to the shared simulator. Training starts from fresh weights
and uses simulator rewards. The four stages cover short reaches, varied
reaches, offset spheres and spheres that block the straight Cartesian reach.
Scenario generation checks the start and goal configurations with forward
kinematics and collision queries. The saved scenes contain start joints, a
Cartesian goal and sphere geometry.

The run saves each stage checkpoint and compares the initial and final greedy
actors on matched active- and distant-sphere cases from a separate seed. A
checkpoint includes the replay buffer and optimizer state. The audit records
success, failure type, goal error and clearance for every episode.

The first standalone session completed 18,032 interactions. In the held-out
audit, the final actor reached 0 of 12 active-sphere goals and 1 of 12 matched
distant-sphere goals. The active runs ended in 12 collisions. The distant runs
ended in three collisions, seven joint-limit violations, one timeout and one
success. These results establish the standalone training baseline.

## Historical waypoint planner demo

On the `TD3` branch, run this from the repository root in MATLAB.

```matlab
addpath(fullfile(pwd, "Scripts", "TD3"));
report = runTD3ObstacleAvoidanceDemo();
```

This earlier comparison animates the Panda reaching around a static sphere. It also runs a
matched reach with the same start and target and a distant sphere. Both routes
are planned from the scene geometry during the run. The table reports the
planning method, outcome, steps, goal error, and minimum clearance for both
reaches. The demo uses the planner alone and includes the required scene
geometry in its entry point.

For automated verification, call `runTD3ObstacleAvoidanceDemo(Visualize=false)`.

## TD3 Curriculum

This section records the earlier curriculum that used verified routes for
scenario sampling and optional demonstrations.

From the repository root, add `Scripts/TD3` to the MATLAB path. Run one stage at
a time with `trainTD3Curriculum`. The stages cover short reaches (`reach`),
sphere-blocked local detours (`detour`), detours with varied approach headings
(`detour-wide`), and blocked approaches around sampled obstacles (`path-detour`).
The `p25`, `p50`, and `p100` stages retain 25%, 50%, and 100% of each planned
route, respectively.

`reach-varied` and `path-detour-short` share the same sampled starts and
targets when given the same seed. These tasks limit the initial Cartesian
distance to 0.30 m and the active-obstacle reference route to 100 steps.
`reach-varied` puts the sphere out of reach and uses the verified direct
route for demonstrations. The matched obstacle stage keeps the sphere on
the direct path and uses the verified detour.

```matlab
addpath(fullfile(pwd, "Scripts", "TD3"));
runDir = trainTD3Curriculum(Stage="reach", StepBudget=4000, ...
    EvaluateEvery=1200, BootstrapCases=96, BootstrapEpochs=45, ...
    CriticWarmupSteps=800, ActorLearnRate=1e-5, PolicyUpdateFrequency=4, ...
    ResidualScale=0.025);
report = auditTD3Curriculum(Checkpoint=fullfile(runDir, "best.mat"), ...
    Stage="reach", Seed=3198, NumCases=20);
```

Each run saves its initial policy, online checkpoints, frozen validation cases,
and results under `Training_Results/TD3/Curriculum/`. Obstacle warm starts use
verified active and distant-sphere demonstrations. Check the logged promotion
gate and audit the selected checkpoint on a fresh seed before expanding the
task. Obstacle audits can use `RequireBlocked=true` and report results with the
sphere both active and distant. To fit a fresh anchor in a later stage, start
with the plain actor in `bootstrap.mat`.

Obstacle warm starts can set `NearObstacleWeight` to give more weight to
demonstrations within the simulator's obstacle safety distance.
`collectTD3ObstacleRecoveries` generates additional demonstrations from
retained poses in failed training rollouts. For paired evaluation and
training, `DistantReachCheckpoint` can preserve a fitted reaching actor
on the curriculum's distant-sphere cases.

### TD3 with planned waypoints

`planTD3ReferenceRoutes` uses the start joints, Cartesian goal, and sphere
geometry to find a route. It tests direct joint-space routes to alternative
inverse kinematics solutions and uses RRT when needed. It checks the resulting
waypoints against the simulator's joint and collision constraints. A missing
route counts as a failed episode.

```matlab
addpath(fullfile(pwd, "Scripts", "TD3"));
setup = TD3_Experiment(EnvironmentMode="diagnostic", Seed=4701);
state = setup.env.Info;
scene = struct('q',state.q,'target',state.target, ...
    'center',state.obstacle.Pose(1:3,4),'radius',state.obstacle.Radius);
[routes, planning] = planTD3ReferenceRoutes(setup.env, scene, Seed=4711);
baseline = evaluateTD3WaypointPolicy(setup.env, routes);
```

For a residual TD3 trial, supply `trainTD3WaypointPilot` with a planned training
bank, matched active- and distant-sphere development banks, and a new output
directory. Include both obstacle conditions in training and use different start
and goal pairs for development. The pilot compares greedy learned corrections
with the planner alone on the same routes and evaluates with the step guard off.
The default pilot tests 5% and 12% residual scales with one replay batch of
64 transitions per interaction, a 320-step critic warm-up threshold, and an
actor update every four replay batches after warm-up. It saves the planner
baseline, the trained agents, and the paired development results.

The planner reached 31 of 32 active-sphere targets and 32 of 32 matched
distant-sphere targets across two held-out short-detour banks in MATLAB R2024b
simulation. One active case had no valid plan within the planner's search
budget. The completed rollouts had zero collisions and joint-limit violations.
The 5% and 12% policies matched the planner's success count on the development
bank and had lower mean active-sphere task return. On the second held-out bank,
the 5% policy reached every target with zero hard failures in both conditions,
matching the planner with a median paired difference of zero steps. The planner
is the current baseline for further TD3 experiments.

To run a waypoint lookahead pilot, set `LookaheadSteps=4` in
`trainTD3WaypointPilot`. A single continuous action selects how far ahead to aim
along the route. Zero follows the original waypoint controller, and negative
actions slow the move toward the current waypoint. The simulator checks each
proposal and can fall back to the original waypoint when it rejects a move.
The lookahead pilot uses this guard in both training and evaluation.

Evaluate a saved lookahead agent with `evaluateTD3WaypointPolicy` using its
`lookaheadSteps` value and `Guard=true`. Use `FixedLookaheadAction=0.75` without
an agent for a constant lookahead control. Compare matched target success,
steps, minimum clearance and guard interventions.

In the 2,810-interaction lookahead pilot, the planner, fixed lookahead, and TD3
each reached all 20 held-out long-detour targets and all 20 matched
distant-sphere targets. On active routes, fixed lookahead saved a median of four
steps per pair and reduced minimum clearance by up to 1.58 mm. TD3 took a median
of two extra steps per pair. The planner remains the baseline.

## Documentation

- [Environment Design](docs/Environment-Design.md): mathematics, implementation, validation and compatibility.
- [SAC Workflow](docs/SAC-Workflow.md): research protocols, curricula and historical evidence.
- [Checkpoint Provenance](docs/SAC_Checkpoint_Provenance.json): original and standardized C04 artifact identifiers and hashes.
