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

Both modes expose a finite 21-by-1 observation:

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
row, and ell_j distance to the nearer physical joint limit in radians. For an
accepted transition without timeout:

```
reward = 20*(dOld-dNew) - 0.01 + 10*success
       + 0.10*sum_b(min(c_b/0.05 - 1, 0))
       - 0.02*sum_j(max(0, 1 - ell_j/0.20)^2)
```

The obstacle sum includes all body/base rows, not seven grouped minima. Positive
infinity contributes zero. No additional reward terms are applied.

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
failure, not a passed reset. These updated tests have not been executed during the
source changes; historical validation does not establish their current pass status.

`Scripts/Visualization/pandaEpisodeViewer.m` displays 19 physical state values; its help provides
a packing example. It is independent of observation size and supplies no actions.
`testObstacleSamplingVisualization.m` drives the separate offline sampling inspector.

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

### C16 compatibility evidence and pending verification

Source inspection distinguishes the trained agent from the saved training session:

- The agent is a native `rl.agent.rlSACAgent`. C16 source does not explicitly attach
  a repository controller, tracker or environment to it. Actor/critic networks,
  optimizer state, policy state, entropy and replay remain unchanged.
- `trainingOutcomes` and `guardState` are produced by `snapshot()` as structs. Those
  fields do not require deserializing the original controller/tracker class.
- C16 `config.mat` separately saves `trainingOptions`. Its `StopTrainingValue`
  anonymous callback captures a live `environment.C16TrainingControl`, which owns
  an `environment.PathGuidedTrainingTracker` in the historical source. Restoring
  that callback's captured objects uses historical class names. Rebuild session
  controls/options from the current source rather than loading those old callbacks.
- `SAC_Environment` and `SAC_Experiment` now live in `Scripts/SAC`. Their public
  names and file-local callback names/signatures are unchanged. Add `Scripts/SAC`
  before selective agent loading or rebuilding callbacks. Saved absolute file paths
  and anonymous/local handles may still point to the former `Scripts` locations;
  their restoration requires MATLAB verification. No old-path wrappers are kept.
- Saved `cfg.c16Continuation.ResetFunction` may contain the old name as text. The
  active runner constructs the reset callback directly; it does not resolve that
  metadata string with `feval` or `str2func`.

No compatibility exception is justified for agent-only loading by this source
analysis. This is not proof of the toolbox serializer's actual object graph. MAT
headers confirm v7.3 files exist, but MATLAB deserialization was not executed.
Verify these specific files in a fresh MATLAB session with the cleaned repository:

| Existing C16 Run_001 file | Required runtime verification |
|---|---|
| `best.mat` and `final.mat` | Selectively load `agent`; check native class, 21/7 specs, normalized action bounds, retained optimizer/target/policy/replay state, and policy execution in a rebuilt matching C16 environment |
| `checkpoints/Evaluation_000007.mat` | Same checks for the latest numbered checkpoint; avoid unrelated saved `info` when testing agent-only loading |
| `config.mat` | Selectively load `cfg`, `envCfg`, `pathBanks`, `reachingBank`; verify matching environment reconstruction without loading `trainingOptions` |
| `final.mat` / `trainingStatistics` and checkpoint `info` | Full-session loading may contain toolbox-owned callback graphs; assess separately if needed, rather than assuming it is required to load the agent |

The toolbox-owned serialized agent graph, native training statistics and partial-load
behavior require MATLAB verification. No old file is retained merely for a possible
reference. If actual agent-only loading reveals a historical dependency, identify it
before deciding on a targeted remedy. Results/checkpoints must remain unmodified.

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

For the separate agent-loading check (no training):

```matlab
c16Run = fullfile(pwd,'Training_Results','SAC','C16','Run_001');
saved = load(fullfile(c16Run,'best.mat'),'agent');
class(saved.agent)
getObservationInfo(saved.agent)
getActionInfo(saved.agent)
metadata = load(fullfile(c16Run,'config.mat'),'cfg','envCfg','pathBanks','reachingBank');
[base,obsInfo,actInfo] = SAC_Environment("template",metadata.envCfg);
```

Repeat the selective agent load for `final.mat` and `checkpoints/Evaluation_000007.mat`.
These commands and the updated package layout have not been runtime-verified during
cleanup. No MATLAB, tests, simulations or training were executed.

### Ordinary script subfolders

Only `create_rl_environment.m` and `robot_setup.m` remain at the root of `Scripts`.
SAC entry points are under `Scripts/SAC`, policy diagnostics under
`Scripts/Diagnostics`, and the viewer under `Scripts/Visualization`. These are
ordinary MATLAB path folders. Relocated SAC/diagnostic root discovery uses three
`fileparts` levels from `mfilename('fullpath')`; shared initialization still uses two.
The SAC verification runner and direct SAC tests add `Scripts/SAC`; the C10 playback
script also adds `Scripts/Visualization`. The general environment adds no SAC path.

The two SAC autosaves were older, superseded implementations (including C10 selection
and C11 benchmark defaults now preserved in current functions). The collision-test
autosave had no unique executable lines. All three redundant autosaves were removed.
No unsaved functionality was imported, and no training artifacts were changed.
