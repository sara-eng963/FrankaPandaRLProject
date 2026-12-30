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

### Short reaches with hindsight replay

`trainTD3Hindsight` continues a standalone stage 1 or stage 2 checkpoint with
its original replay. It adds experiences whose goals are later positions
reached by the arm in the same recorded episode. The joint actions and physical
transitions are retained, and the goal-dependent reward and success flag are
recomputed. Original collision and joint-limit failures remain in replay.

```matlab
output = fullfile(pwd, "Training_Results", "TD3", "Hindsight_FirstRun");
mkdir(output);
report = trainTD3Hindsight(Checkpoint=stage2Checkpoint, OutputDirectory=output);
```

Set `stage2Checkpoint` to the path of a standalone `stage-2.mat`. Each training
block saves a checkpoint and evaluates short reaches. The promotion gate
requires at least 10 of 12 successes and at most one collision, joint-limit
violation, or invalid action on both development and a fresh audit.

The first hindsight run added 6,047 simulator interactions. The selected
checkpoint reached 3 of 12 development goals. On a fresh bank it reached 0 of
12 goals, versus 1 of 12 for the starting checkpoint. All 12 trained rollouts
ended at a joint limit, and median final goal error fell from 370 mm to 139 mm.
The promotion gate held training at the short-reaching stage.

A saved hindsight checkpoint can continue with the same replay history. Set
`Joint5RewardWeight` and `Joint5MarginRad` to add a quadratic training cost
inside the specified clearance from either joint-5 limit. The trainer applies
the reward difference to existing replay, and both arms of the comparison use
the standard simulator for evaluation.

In the matched short-reach trial, each reward reached 2 of 12 fresh targets.
The original reward produced five collisions and five joint-7 violations.
The extra joint-5 cost produced ten joint-7 violations and zero collisions.
The starting checkpoint reached zero targets and hit joint 5 in all twelve
cases. The joint-7 violations occurred at steps 200 through 246, beyond the
150-step short-reach training horizon. Both trained policies missed the
short-reach promotion gate.

Set `MatchAuditHorizon=true` to train with the 400-step evaluation horizon.
When extending a shorter run, the trainer converts recorded early timeouts
to replay truncations. Validated joint-limit and collision failures retain
their terminal status. `Joint7RewardWeight` and `Joint7MarginRad` add the
same clearance cost to joint 7.

Use `SelfClearancePairs=["panda_link5" "panda_link7"]`,
`SelfClearanceMarginM=0.035`, and `SelfClearanceWeight=0.40` to reproduce the
targeted clearance trial. Each accepted step within 35 mm of the selected
link pair incurs a quadratic cost based on the simulator's collision geometry.
The trainer applies the same cost to the corresponding checkpoint replay poses.
`evaluateTD3Agent` can return the body pairs involved in failed commands and
their last accepted clearances. All ten collisions in the 400-step pilot's
fresh audit involved links 5 and 7.

The 35 mm trial added 6,007 simulator interactions. Its selected checkpoint
reached 4 of 12 development targets with zero collisions and eight joint-limit
violations. On a fresh set of 12 short reaches, the starting actor reached two
targets and self-collided ten times. The selected actor reached six targets,
with zero collisions and six joint-5 limit violations. Median final error fell
from 79 mm to 58 mm. Joint 5 also accounted for all eight development failures.
The short-reach promotion gate remains unmet.

To give the actor more practice in a difficult goal direction, configure
`ReachFocusDirection` as a Cartesian column vector, `ReachFocusFraction` as
the share of focused training resets, and `ReachFocusHalfAngleDeg` as the
cone half-angle. Focused short reaches sample new start and goal poses using
the same endpoint checks. Development and audit scenes use the standard
short-reach distribution.

In the directional trial, half the training resets focused on a 60-degree
cone around negative X. The selected actor passed development after 6,011 new
interactions, reaching 12 of 12 targets without hard failures. On the fresh
standard audit it reached 11 of 12, with one collision and zero joint-limit
violations. The starting actor reached 5 of 12 with seven joint-5 limit
violations. Within the cone, the result improved from zero of four reaches
to four of four. The short-reach gate passed.

A separate audit of 12 new scenes within the negative-X cone went from zero
of 12 reaches and 12 joint-5 limit violations to 12 of 12 reaches with zero
hard failures. The one collision in the standard audit involved links 5 and 7.

### Medium reaches with short-reach retention

Set `Stage=2` in `trainTD3Hindsight` and resume from a checkpoint that passed the
short-reach gate. The sampler draws 70% medium reaches at 42–130 mm and 30%
short reaches at 23–58 mm. Directional focus still applies to short training
resets. The trainer grows the replay buffer when needed to preserve all
existing and budgeted transitions.

Development and fresh audit each use two independently seeded banks of 12
scenes. Both distance ranges must reach at least 10 targets with at most one
hard failure on both evaluations. The audit report saves the starting and
trained results for each range, along with the scenes and collision diagnostics.

The first mixed-distance trial added 8,301 interactions. Its best trained
checkpoint reached 6 of 12 medium and 4 of 12 short goals on the fresh audit.
The starting checkpoint reached 9 medium and 11 short goals on the same
scenes. The training trial missed the promotion gate. Use a positive
`ActorLearnRate` to override the checkpoint's actor learning rate when
testing a smaller update size.

A second trial restarted from the same actor with its learning rate reduced
from 0.0002 to 0.00002. After 4,309 interactions, the selected actor reached
2 of 12 medium goals and 5 of 12 short goals on its fresh audit. The starting
actor reached 9 medium and 12 short goals on those scenes. On the first
medium audit, two of the starting actor's failed episodes came within 21 mm
of the target before moving more than 110 mm away and hitting a joint limit
or self-colliding. The short-reach checkpoint remains the starting point.

### Recovery starts near the target

`collectTD3RecoveryScenes` runs the greedy actor on independently seeded
medium reaches and records the closest accepted pose from qualifying missed
goals. A recovery pose must be outside the success radius and within 40 mm
of the original goal, with valid workspace bounds, joint margins and collision
geometry. Each selected rollout contributes its start pose and original scene.

Pass the collected scenes as `RecoveryScenes` to `trainTD3Hindsight` and set
`RecoveryFraction` to mix them into live resets. Training perturbs the seven arm
joints within 0.025 rad when the resulting start passes the same checks. The
actor generates every action from the reset onward. The standard development
and audit banks continue to sample short and medium reaches independently.

The first recovery trial used 13 starts and a 35% recovery reset share. After
4,420 interactions, the selected actor reached 11 of 12 medium goals on the
fresh audit, up from 7 of 12 for the starting actor, with zero self-collisions
and one joint-limit violation. Its short audit reached 10 of 12 with two
joint-limit violations. Development reached 9 medium and 7 short goals out
of 12 each. The combined promotion gate remained unmet.

On 12 independently collected recovery starts, the starting actor reached
zero goals and the selected actor reached all 12 with zero hard failures.
All three failures in the selected actor's standard fresh audits were joint-7
limit violations.

For Stage 2, `ShortReachFraction` sets the short share of ordinary resets.
`RecoveryFraction=0.20` and `ShortReachFraction=0.4375` give an overall mix of
45% medium reaches, 35% short reaches and 20% recovery starts.

With this mix, the first continuation passed development after 1,387
interactions with 12 medium and 11 short reaches out of 12 each. On fresh
scenes, it reached 9 medium and 11 short goals. The starting actor reached
11 medium and 7 short goals on the same scenes. All four failures in the
trained fresh audits hit joint 7, leaving the combined gate unmet.

Raising the joint-7 proximity cost from 0.55 to 0.75 shifted the fresh
failures to self-collisions. The best checkpoint from the 4,971-interaction
trial reached 3 medium and 10 short goals out of 12 each, with 11 collisions
and zero joint-limit violations across both banks.

`Joint7ActionWeight` applies a quadratic reward cost to the normalized joint-7
command on accepted training steps. The trainer applies the cost difference to
saved replay. The command still goes directly to the shared simulator.

With `Joint7ActionWeight=0.08`, the 4,952-interaction continuation reached
10 medium and 12 short goals out of 12 each on the fresh audit, up from
9 and 11 for its starting checkpoint. Its two medium failures were both
link-5/link-7 contacts. It reached 8 medium and 12 short goals in development,
with the same body pair involved in all four failures.

An additional retained-actor confirmation reached 24 of 24 short goals
without hard failures and 20 of 24 medium goals with four collisions. The
medium result met the success target for the larger bank and
exceeded its two-hard-failure limit.

The continuation with the self-clearance margin reduced from 35 mm to 15 mm
passed the combined reaching gate after 4,223 interactions. Development
reached 11 medium and 12 short goals. The fresh audit reached all 24 goals
without collisions or joint-limit violations.

### Offset-obstacle training

Set `Stage=3` in `trainTD3Hindsight` after passing the combined reaching gate.
Stage 3 adds offset spheres to the live curriculum. Development and fresh
audit keep the short and medium banks and add a matched offset-reach pair.
Each pair uses the same start joints, target and sphere radius in both
conditions. The second condition moves the sphere to `[3;3;3]`.

The first offset-obstacle run recorded 4,241 interactions. The selected actor
reached all 12 short and all 12 medium goals in the fresh audit. On the matched
offset goals it reached 11 of 12 with the sphere distant and zero of 12 with
the sphere active. The active trials had ten sphere contacts and two joint-limit
violations. At the end of training, active-sphere experience made up 4.57% of
replay and one of 50 active training episodes reached its goal. The offset
promotion gate remains unmet.

For a gentler Stage 3 start, set `OffsetDistanceRangeM=[0.042 0.130]`,
`OffsetStartClearanceM=0.020` and `OffsetLateralRadiusRange=[2.0 3.5]`.
`OffsetPlacementAttempts=16` lets the sampler retry sphere placement for
each valid start and goal pair.
This keeps goals in the medium-reach range and starts with at least 20 mm
of robot-to-sphere clearance. The offset development and audit banks use
the same geometry settings as training.

`ReplayAnchorTransitions=7000` starts the run from the latest complete
hindsight batches containing at least 7,000 transitions when available.
The source checkpoint retains its full buffer. The new checkpoint stores
the reduced replay and the number of earlier simulator steps omitted from it,
so the same agent can resume with its optimizer and cumulative step count.

In the first gentler trial, the starting actor reached 7 of 12 fresh active
goals and all 12 matched distant goals. Its selected continuation reached
5 active and 1 distant goal out of 12 each. Ordinary reaching regressed
on both fresh banks. The full 6,433-step run ended with 12.78% active-sphere
replay and 10 successes in 34 active training episodes.

`WarmupCriticsFirstBlock=true` uses the first interaction block for critic
updates while the actor supplies simulator actions. The trainer checks that
the critic changed and the actor parameters stayed identical. Subsequent blocks
use `PolicyUpdateFrequency` when supplied and qualify the checkpoint using
development and fresh audit results.

The conservative retry kept 21,532 reaching transitions and used a
1,203-interaction critic-only warm-up, followed by an actor update every
eight critic batches. Its selected checkpoint came from the 2,600-step
block of a 5,946-step run. In the fresh paired audit it reached 7 of 12
active goals and 12 of 12 matched distant goals, up from 6 and 11 for
the starting actor. Both ordinary reaching banks stayed at 12 of 12.
The five active failures were sphere collisions, so the offset gate
remains unmet.

### Recovery before sphere contact

`collectTD3ObstacleRecoveryScenes` records a collision-free joint pose from
the approach to each qualifying sphere-only collision. It uses the last
eligible pose with 10–19 mm of sphere clearance and keeps the original goal
and obstacle geometry. The recovery bank stores poses and scenes from
independently seeded rollouts. The actor supplies the actions during training.

`ObstacleRecoveryScenes` and `ObstacleRecoveryFraction` mix these starts
into training. The sampler perturbs the seven arm joints by up to 0.008 rad
and accepts a variant only if it passes the workspace, joint and collision
checks with 8–20 mm of sphere clearance. The standard evaluation still uses
fresh offset, matched distant, short and medium scenes. An independently
collected pre-contact bank can measure recovery from near an active sphere.

The first run used 19 collected starts for 25% of live resets and trained
for 4,831 simulator steps. The selected checkpoint reached 8 of 12 fresh
active-sphere goals with four sphere contacts. The starting checkpoint
reached 10 of 12 with two contacts. Both reached 12 of 12 in each of the
matched distant, short and medium banks. Both policies hit the sphere in
all 12 independent pre-contact starts. The selected checkpoint missed
the promotion gate, so the starting checkpoint remains the candidate.

### Training on changes in sphere clearance

`SphereClearanceProgressWeight` sets the training reward per meter of gain
in the minimum arm-link clearance. `SphereClearanceProgressMarginM` caps
both the previous and new clearance before taking their difference. Losses
in clearance reduce the reward. The fixed base is excluded from this
reward, and the simulator still checks collisions against the full robot.
The term applies to accepted nonfailure steps, including successful
reaches. Existing replay, including hindsight copies, is rescored from its
stored link-clearance observations when the reward changes. Evaluation
uses the shared environment and its standard reward.

The first trial used a coefficient of 75 per meter within 30 mm. It
rescored 1,250 of 25,206 saved transitions and ran for 2,681 new simulator
steps. On the fresh offset bank, the retained checkpoint reached 8 of 12
goals with four sphere contacts. The selected trained checkpoint reached
6 of 12 with five sphere contacts. Short and medium reaching without a
nearby sphere each fell from 12 of 12 to 7 of 12. The trial missed the
promotion gate.

A continuation from the frozen-actor warm-up used one quarter of the saved
actor learning rate (5e-6) and ran 1,114 more steps. On its separate offset
bank, the retained and trained checkpoints reached 8 of 12 and 6 of 12
goals, with four and five sphere contacts respectively. Both reached all
12 goals in each of the three distant-sphere control banks. The trained
checkpoint also missed the promotion gate.

The additional audit grouped unseen offset scenes by actual reach distance.
Both policies reached all eight short goals with the sphere active.
The sphere intersected zero of the retained policy's short paths recorded
with the sphere distant. In the medium group, it intersected three of those
paths. The retained actor solved one of those three with the sphere active,
and the trained actor solved zero. Both actors hit the sphere in all 12
independent pre-contact starts. The retained checkpoint remains the candidate.

### Training on obstructed reaches

`selectTD3BlockedScenes` runs the greedy actor with the sphere distant and
checks its accepted poses against the original sphere. A scene qualifies
when the distant rollout reaches the goal and its path intersects the
original sphere. The collector keeps the original start, goal and sphere
for each selected scene. Training actions still come from TD3.

`BlockedScenes` and `BlockedFraction` add these full scenes to training.
`BlockedDevelopmentScenes` and `BlockedAuditScenes` supply separate
12-case sets for selection and the final comparison. The trainer rejects
overlapping targets. For each set, the distant control preserves the start,
goal and sphere radius. The short and medium reaching checks run separately.

The first experiment assigned 24 blocked scenes 60% of training resets
and ran for 2,451 simulator steps. On 12 held-out blocked scenes, the
selected checkpoint reached one goal with 11 sphere contacts. The
retained checkpoint reached zero with 12 contacts. Both reached all
12 goals in each of the matched distant, short and medium controls.
The experimental checkpoint missed the promotion gate.

On a second disjoint 12-scene blocked audit, both checkpoints reached
one goal and hit the sphere in 11 cases. Both reached all 12 goals when
the sphere was distant. The first audit's new detour had a minimum sampled
clearance of 1.1 mm. The retained checkpoint remains the candidate.

### Replay of successful TD3 detours

`collectTD3SuccessfulDetours` runs the TD3 actor with seeded, temporally
correlated exploration noise on blocked training scenes. The collector
keeps successful paths with at least 5 mm of sphere clearance at sampled
poses, including four checks per simulator command. It records the original
goals and actor commands.

`DetourReplayFile` and `DetourReplayCopies` add repeated entries for
these experiences to the TD3 replay buffer. Before appending, the trainer
replays the recorded commands, recomputes rewards with the current training
settings, and checks the scene split and trajectory clearance. Checkpoints
account for the added entries separately from simulator interactions and
hindsight experience. The greedy policy uses the standard simulator at
evaluation.

The first replay-weighting trial collected nine verified paths from 38
blocked training scenes. Their 815 original transitions cleared the sphere
by 6.8–29.9 mm at the closest sampled pose per path. Six copies gave the
detours 16.2% of the starting replay. After 2,837 new simulator steps, the
selected checkpoint reached 3 of 12 first-audit blocked goals with eight
sphere contacts and one timeout. The retained checkpoint reached 1 of 12
with 11 sphere contacts. Both reached 12 of 12 on each distant-sphere
control. The selected checkpoint missed the promotion gate.

The first held-out bank produced zero goals with 5 mm of sampled clearance
for either checkpoint. On the nine scenes used to collect detours, the
greedy policy moved from two to three goals at that clearance criterion.

On the second disjoint 12-scene bank, the retained checkpoint reached one
goal with 11 collisions. The selected checkpoint reached zero with 12
collisions. Both reached all 12 matched distant goals. Neither reached a
goal with 5 mm of sampled clearance on the second blocked bank. The
retained checkpoint remains the candidate.

### Direct actor fit on TD3 detours

`fitTD3DetourActor` fits the existing TD3 actor to its own verified detour
commands and retained-policy reaching commands. Ordinary examples cover
short, medium and matched distant-sphere reaches. Each episode has equal
weight within its bank, with the detour weight concentrated on commands
near the sphere. The critics and replay buffer are preserved during fitting.

The experiment compares actor fits on blocked development cases while
checking ordinary reaching. The selected actor is evaluated on separately
seeded blocked cases. The primary metric is goal completion with at least
5 mm of sphere clearance at four sampled poses per command, including the
endpoint. Distant-sphere controls preserve the original starts and goals.

The trial used 815 commands from nine verified TD3 detours and 1,029
ordinary-reaching commands from 48 retained-policy episodes. The selected
fit improved from 0 of 24 to 1 of 24 development goals at the clearance
criterion. Across two fresh blocked banks, it reached 0 of 24 goals at
5 mm, compared with 1 of 24 for the retained checkpoint. Both completed
one fresh blocked goal and had 23 collisions. Each finished all 12
short and all 12 medium control reaches, as well as all 24 matched
distant-sphere reaches. The retained checkpoint remains the candidate.

On the nine detour training scenes, the fitted actor completed five reaches
at the 5 mm criterion in closed-loop evaluation. The retained actor
completed two. The fit improved on the demonstrated scenes while its
clearance score on fresh scenes fell from one to zero.

### Training detours from varied obstacle geometry

`OffsetRadiusRangeM` and `OffsetStartSpreadScale` vary Stage 3 sphere
sizes and starting joint poses. The collector uses three geometry groups
and compares the distant-sphere actor path against the active sphere.
An optional `InsetRadiusM` identifies grazing intersections by checking
the same path against a smaller sphere. Accepted cases retain their full
original sphere.

Commands come from the retained and self-imitation TD3 actors, using
seeded exploration. The training bank excludes the known development
and audit targets. It keeps one verified path per new scene and replays
the combined bank with the original goals, sphere geometry and 5 mm
sampled clearance before it is used for fitting.

The collection added nine detours in each of three sphere-size groups.
With the original nine examples, the bank contains 36 verified paths,
36 distinct starts and sphere centers, and 2,079 TD3 commands. The new
sphere radii span 13.5–31.2 mm, compared with 22.9–27.6 mm in the
original bank. Coverage increased from four to six placement octants
relative to the starting end effector. All 36 paths passed replay
verification with at least 5 mm of sampled clearance.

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
