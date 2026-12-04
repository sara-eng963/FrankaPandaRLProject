# General-purpose Panda environment

The supported implementation is MATLAB `rlFunctionEnv`, constructed by
`Scripts/create_rl_environment.m`. The environment does not depend on an algorithm,
agent, curriculum, checkpoint, validation bank or training result.

## Physical task and resets

The Franka Panda has seven controlled revolute joints and two finger joints fixed
at 0.04 m. Configured sample time is 0.05 s, horizon 400 steps, maximum joint
increment 0.01 rad, and reaching tolerance 0.02 m. Motion is kinematic; no torque,
velocity or dynamic integration model is introduced.

The workspace is x=[0.30,0.65], y=[-0.30,0.30], z=[0.15,0.60] metres. It constrains
accepted starts and targets, not intermediate motion.

- `diagnostic` (default): ready configuration, target offset [0.10;0;0] m,
  distant 0.03 m sphere centered at [3;3;3] m, deterministic physical reset.
- `training`: randomized starts, Cartesian targets validated with position-only
  IK, and a static sphere with radius in [0.03,0.06] m. Uses mixed EE-tube/arm-sweep
  sampling with arm probability 0.5 and at most ten complete-scenario attempts.

Start half-widths about the ready pose are [30 40 30 30 30 35 40] degrees, clamped
to joint limits. Target distance is 0.15–0.50 m; obstacle fraction is 0.4–0.6 and
lateral offset 0.02–0.08 m. Sphere placement is radius-aware and requires full
workspace containment and safe start/goal configurations. Accepted targets are
filtered by feasibility; they are not uniformly distributed after rejection.

The reusable IK solver uses zero orientation weights, up to 200 target proposals
and three initial guesses per admissible proposal, 100 iterations and a one-second
solve limit, with independent FK tolerance 0.001 m. RRT uses 750 iterations,
connection distance 0.3 and validation distance 0.01. Projected fixed-gripper routes
are rechecked in executable subdivisions and must fit the 400-step horizon.
These are discrete collision checks, not continuous swept-volume guarantees.
Bounded failure is reported explicitly; it does not prove mathematical infeasibility.
IK/RRT run only during scenario generation and feasibility verification.

## Observation and action contract

Both modes expose a finite 21-by-1 observation. For joint j, normalization maps
its physical interval to [-1,1]:

$$
\hat q_j=2\frac{q_j-q_{j,\min}}{q_{j,\max}-q_{j,\min}}-1.
$$


| Indices | Representation |
|---|---|
| 1–7 | `2*(q-qMin)./(qMax-qMin)-1` |
| 8–10 | `(target-pEE)/0.10` |
| 11–13 | `obstacleCenter/3.0` |
| 14 | `obstacleRadius/0.10` |
| 15–21 | `min(groupSurfaceClearance/0.20,1)` |

Groups 1–6 are `panda_link1` through `panda_link6`. Group 7 is the minimum over
`panda_link7`, `panda_link8`, `panda_hand` and both fingers. The fixed base is not
one of the seven groups. Distances are physical surface separations from the
existing robot collision geometry, not distances to link origins. Positive
infinity denotes absent geometry and saturates to one; NaNs are rejected.
Cartesian features are scaled without clipping and can exceed magnitude one.
Remaining episode time is not observed.

Actions are seven continuous values bounded by [-1,1]. Each is multiplied by the
configured 0.01 rad maximum increment, without clipping. Nonfinite/out-of-range
actions terminate with failure code 1; wrong action length asserts. Physical joint
limits and full-arm self/obstacle collisions are checked before accepting motion.

## Reward and termination

Let d be target distance, c_b the physical surface clearance for every body/base
row, and ell_j distance to the nearer physical joint limit in radians:

$$
d_t=\|p_g-p_{EE,t}\|_2,\qquad
\ell_{j,t}=\min(q_{j,t}-q_{j,\min},q_{j,\max}-q_{j,t}).
$$

For an accepted transition without timeout:

```
reward = 20*(dOld-dNew) - 0.01 + 10*success
       + 0.10*sum_b(min(c_b/0.05 - 1, 0))
       - 0.02*sum_j(max(0, 1 - ell_j/0.20)^2)
```

| Parameter | Value |
|---|---:|
| Progress weight | 20 |
| Step cost | 0.01 |
| Success bonus / failure penalty | 10 / 10 |
| Joint-limit weight / margin | 0.02 / 0.20 rad |
| Obstacle weight / safety distance | 0.10 / 0.05 m |

The obstacle sum includes all body/base rows, not seven grouped minima. Each
clearance term is zero outside the 0.05 m safety margin and decreases linearly
inside it; positive infinity contributes zero. Joint shaping is quadratic inside
its 0.20 rad margin and zero outside it. Neither proximity term replaces hard
collision/limit rejection. No additional reward terms are applied.

| Condition | Code | Reward/state behavior |
|---|---:|---|
| Invalid action | 1 | Exactly -10; retain previous pose and cache |
| Joint-limit violation | 2 | Exactly -10; retain previous pose and cache |
| Collision | 3 | Exactly -10; retain previous pose and cache |
| Timeout without success | 4 | `20*(dOld-dNew)-0.01-10`; accept safe motion, skip both proximity terms |
| Success, distance <=0.02 m | 0 | Bonus and both proximity terms apply |

Success takes precedence over timeout at step 400. Step count advances on rejected
actions. Accepted motion updates the full clearance cache from the same exhaustive
query used for collision/reward; rejected motion retains the previous cache. Reset
reuses accepted validation distances for the actual final pose and sphere. Encoding
does not issue additional collision queries. Named-body mapping is independently
verified once per environment construction, with an associated startup cost.

## Implementation and compatibility

- `Scripts/robot_setup.m`: robot, physical limits, exclusions and course settings.
- `Scripts/create_rl_environment.m`: parameters, mapping, specs and callbacks.
- `+environment/+main/resetFunction.m`: state validation, scenarios, cache, observations.
- `+environment/+main/resetEpisodeWithRetries.m`: bounded complete-scenario retries.
- `+environment/+scenario/configureScenarioParameters.m`, `sampleGoalConfiguration.m`,
  `checkScenarioFeasibility.m`: shared scenario settings and IK/RRT validation.
- `+environment/+main/stepFunction.m`: scaling, transition, reward and observations.
- `+collision` and `+kinematics`: shared physical queries and transforms.

The creation script sets `params.normalizedInterface=true`. Omitted/false retains
the low-level legacy contract: physical actions, raw 14-vector, and no core
joint-limit shaping. Existing adapters continue to own their scaling, encoding and
joint shaping. Existing optional obstacle shaping remains applied once. Do not wrap
the standard environment in an adapter that repeats these operations. Changing
only this flag does not restore an old creation profile's reward coefficients.

## Initialization and manual checks

From the repository root:

```matlab
rng(2026,'twister');
environmentMode = "training";  % Or "diagnostic"
run('Scripts/create_rl_environment.m');
getObservationInfo(env)
getActionInfo(env)
obs = reset(env);
[nextObs,reward,isDone] = step(env,zeros(7,1));
state = env.Info;
```

Constructor validation itself resets/steps the environment and consumes scenarios;
seed before construction. Scenario resets advance the caller's random stream and
do not reseed. Solver construction isolates its own RNG initialization; time limits
can affect repeatability under load. The configured sample time is a task setting,
not wall-clock pacing of calls to `step`.

```matlab
run('tests/testStepFunction.m'); % Legacy core behavior, explicitly retained
trainingEnvironmentTestOptions = struct('nResets',5,'seed',314159);
run('tests/testTrainingEnvironment.m');
environmentDiagnosticOptions = struct('nEpisodes',3,'doVisualize',false, ...
    'seed',314159,'obstacleSamplingMode',"mixed");
run('tests/testEnvironment.m');
resetReliabilityOptions = struct('nResets',20,'maxScenarioAttempts',10, ...
    'seed',314159,'obstacleSamplingMode',"mixed");
run('tests/testResetReliability.m');
```

The integration test covers normalized specs/scaling, coefficients, independent
physical/cache checks, grouped features, rejection, success/timeout precedence and
legacy parity. Scenario diagnostics retain endpoint, workspace, radius, IK/RRT,
rejection-accounting and replay checks. Reliability reports reset exhaustion as a
failure, not a passed reset. The maintainer's confirmed post-reorganization,
pre-merge results are recorded below. No regression suite was rerun during this
documentation revision or independently after merging into `main`.

`Scripts/Visualization/pandaEpisodeViewer.m` displays 19 physical state values; its help provides
a packing example. It is independent of observation size and supplies no actions.
`testObstacleSamplingVisualization.m` drives the separate offline sampling inspector.

## Confirmed runtime validation

The maintainer supplied these results from runtime checks after repository
reorganization and before merging into `main`. This record is reported evidence,
not a new execution during documentation editing; no independent post-merge rerun
is claimed. The commands in the preceding section use the reported test settings.

### Basic environment and step regression

| Check | Reported result |
|---|---|
| Environment creation | PASS |
| Observation / action dimensions | 21-by-1 / 7-by-1 |
| Normalized action bounds | [-1,1] |
| Finite observations and reward | PASS |
| Basic smoke-check seed | 2026 |
| Seeded zero-action reward | -0.036625 |
| `tests/testStepFunction.m` | PASS; batch randomized-reset fixture: 30 episodes |

The zero-action reward is a reported seeded sample, not a universal expected value:
zero motion still incurs step and proximity terms. Constructor/reset random draws
and scenario geometry affect the result.

The step regression retained its explicit legacy low-level fixtures. It verified
valid and zero-action transitions, joint-limit rejection, obstacle/self-collision
rejection, success, timeout, valid resets, seeded reproducibility, workspace
constraints, randomized starts/targets/spheres and diagnostics. Its diagnostic
fixtures do not redefine the shared environment's default settings.

### Training-environment regression

`tests/testTrainingEnvironment.m`: **PASS**, with `nResets=5`, `seed=314159`.
Coverage included observation/action scaling, reward calculations, physical
clearances and cache consistency, rejected transitions, terminal-condition
precedence, legacy interface parity, diagnostic/training integration, state handoff
and seeded replay.

### Raw scenario diagnostics

`tests/testEnvironment.m`: **assertions PASS**, with `nEpisodes=3`, `seed=314159`,
`obstacleSamplingMode="mixed"`, `doVisualize=false`.

One of three individual scenario attempts was accepted; two were correctly rejected
during obstacle generation. FK, workspace, obstacle radii, endpoint collision safety,
route constraints, rejection accounting and reproducibility assertions passed.
**This is 1/3 accepted raw scenarios, not three successful resets.** It is distinct
from the complete-scenario retry-wrapper experiment below.

### Complete-scenario reset reliability

`tests/testResetReliability.m`: **PASS**, with `nResets=20`,
`maxScenarioAttempts=10`, `seed=314159`, `obstacleSamplingMode="mixed"`.

| Measurement | Reported result |
|---|---:|
| Successful requested resets | 20/20 |
| Exhausted requested resets | 0 |
| Mean complete attempts per requested reset | 1.35 |
| Maximum complete attempts | 3 |
| Mean reset time | 1.7112 s |
| Maximum reset time | 4.4007 s |
| EE-tube requested resets | 14/14 successful |
| Arm-sweep requested resets | 6/6 successful |
| Rejected complete-scenario attempts recovered by retries | 7 |

These measurements describe this sample, not guaranteed reliability for all seeds,
configurations or machines. Timings are observations, not performance bounds. A
failed raw attempt recovered by retries is different from exhausting an entire
requested reset.

### C16 agent check

Selective loading of `agent` from
`Training_Results/SAC/C16/Run_001/final.mat` was **verified**:

- Native `rlSACAgent` loaded successfully.
- Observation/action dimensions were 21-by-1 and 7-by-1.
- Replay capacity and retained experience count were both 100,000.
- The policy generated a valid normalized action.
- A single step in the reorganized general-purpose environment succeeded.

This establishes selective loading and a limited interface interaction. It does
**not** verify full historical training-session restoration, optimizer-state
equivalence, uninterrupted C16 training continuation, C16 benchmark performance
equivalence, or any other saved checkpoint. See the loading notes below.

## Package layout and C16 loading

There is one authoritative file per implementation. The root of `+environment`
contains only `+main`, `+scenario` and `+curriculum`. Historical global aliases and
class facades have been removed; historical source versions remain in Git.

| Package | Implementations |
|---|---|
| `environment.main` | `stepFunction`, `resetFunction`, `resetEpisodeWithRetries` |
| `environment.scenario` | `configureScenarioParameters`, `sampleGoalConfiguration`, `checkScenarioFeasibility`, `visualizeObstacleSampling` |
| `environment.curriculum` | `samplePathGuidedScenario`, `selectPathGuidedStarts` |
| `sac.training` | `resetC16Episode`, `C14TrainingControl`, `C15TrainingControl`, `C16TrainingControl`, `PathGuidedTrainingTracker` |
| `sac.evaluation` | `evaluateC15Policies`, `evaluateC16Policies`, `buildPathGuidedReverseBank` |
| `sac.legacy` | `reverseCurriculumStart`, `diagnoseExpertDemonstrations`, `executeExpertDemonstration`, `stepNormalizedAction`, `stepNormalizedWithLimitPenalty`, `evaluatePandaCurriculum`, `ExpertDemonstrationCoordinator`, `PathGuardedResumeControl` |

The validation-bank builder fixes C12A settings, seeds, counts and levels, so it
belongs to SAC evaluation. Its reusable sampler and selector remain in the general
curriculum package. Historical exception identifiers are unchanged because callers
catch them; they do not imply a dependency on old file locations.

The six controller/tracker classes now contain their complete original implementations
in the SAC packages and inherit directly from `handle`. Their properties, methods,
coefficients, protocols and training logic are unchanged; only qualified self references
were updated. No old class definitions, subclasses, adapters or forwarding entry
points are retained. Active scripts, callbacks, diagnostics and tests call the actual
implementations. Initialization and SAC experiment invocation remain unchanged.
The standard environment has no SAC calls or saved-artifact requirements.

### C16 agent compatibility and remaining checks

The [confirmed runtime record](#c16-agent-check) establishes selective loading and
one shared-environment step for **C16 Run_001 `final.mat` only**. Earlier blanket
statements that all agent loading was unverified are obsolete. This result does
not establish preservation/equality of every serialized learning-state component.

Source inspection explains the distinction between the agent and training session:

- `trainingOutcomes` and `guardState` are saved as struct snapshots.
- Historical C16 `config.mat` separately saves `trainingOptions`. Its
  `StopTrainingValue` callback captures the original controller/tracker objects
  under their old class names. Rebuild session controls/options from current source
  rather than assuming those historical callbacks can be restored.
- The public functions and file-local callback names are preserved in
  `Scripts/SAC/SAC_Environment.m` and `Scripts/SAC/SAC_Experiment.m`. Saved handles
  may still contain old source paths; selective agent loading does not validate
  every saved anonymous or file-local handle.
- A historical `cfg.c16Continuation.ResetFunction` string is provenance metadata;
  the active runner constructs its reset callback directly, without `feval` or
  `str2func` on that string.

| Artifact / behavior | Current evidence boundary |
|---|---|
| C16 Run_001 `final.mat`, selective `agent` load | Verified for native agent type, 21/7 interface, replay capacity/count, normalized action and one general-environment step |
| Optimizer, target-network and policy-state equivalence | Not established by the reported check |
| `best.mat`, numbered checkpoints and other agents | Not covered by this reported compatibility check |
| Saved `trainingOptions`, `trainingStatistics` and checkpoint `info` | Full-session/callback restoration remains unverified |
| Uninterrupted continuation / C16 benchmark equivalence | Remain unverified |

No historical wrappers or compatibility subclasses are retained. Keep results and
checkpoints unchanged; use matching historical source from Git if restoration of
an old training session requires it.

The existing C16 entry point is a fixed C15-to-C16 experiment: it loads C15 Run_001
`final.mat` and rejects a different starting checkpoint. It is not an arbitrary
C16-resume API. That training logic was intentionally not changed. Loading a C16
agent and continuing with freshly constructed controls must be validated separately;
exact uninterrupted trainer-state restoration is not established.

New provenance recursively hashes the authoritative environment and SAC packages,
all MATLAB files under `Scripts` (including ordinary subfolders), collision and kinematics. Historical saved configurations/hashes and
both results directories remain untouched and ignored by Git.

For manual source resolution and environment regression in a fresh MATLAB session:

```matlab
addpath(pwd,fullfile(pwd,'Scripts'),fullfile(pwd,'Scripts','SAC'),fullfile(pwd,'tests'));
rehash;
which environment.main.stepFunction -all
which sac.training.C16TrainingControl -all
run('tests/testStepFunction.m');
trainingEnvironmentTestOptions = struct('nResets',5,'seed',314159);
run('tests/testTrainingEnvironment.m');
```

To reproduce the reported selective final-agent interface check manually (no training):

```matlab
c16Run = fullfile(pwd,'Training_Results','SAC','C16','Run_001');
addpath(pwd,fullfile(pwd,'Scripts'),fullfile(pwd,'Scripts','SAC'));
saved = load(fullfile(c16Run,'final.mat'),'agent');
class(saved.agent)
getObservationInfo(saved.agent)
getActionInfo(saved.agent)
saved.agent.ExperienceBuffer.MaxLength
saved.agent.ExperienceBuffer.Length
environmentMode = "training";
rng(2026,'twister');
run('Scripts/create_rl_environment.m');
obs = reset(env);
policy = getGreedyPolicy(saved.agent);
action = getAction(policy,{obs});
[nextObs,reward,isDone] = step(env,action{1});
```

This command sequence is a source-reviewed way to repeat the same category of
interface check; the exact original policy mode/action was not supplied. Other
checkpoint loads and performance benchmarks are separate checks. No MATLAB, tests,
simulations or training were executed during this documentation revision.

### Ordinary script subfolders

Only `create_rl_environment.m` and `robot_setup.m` remain at the root of `Scripts`.
SAC entry points are under `Scripts/SAC`, policy diagnostics under
`Scripts/Diagnostics`, and the viewer under `Scripts/Visualization`. These are
ordinary MATLAB path folders. Relocated SAC/diagnostic root discovery uses three
`fileparts` levels from `mfilename('fullpath')`; shared initialization still uses two.
The SAC verification runner and direct SAC tests add `Scripts/SAC`; the C10 playback
script also adds `Scripts/Visualization`. The general environment adds no SAC path.

The redundant SAC autosaves contained older C10/C11 implementations; their useful
behavior remains in current source/history. The collision-test autosave had no unique
executable lines. Those autosaves were removed without changing training artifacts.
