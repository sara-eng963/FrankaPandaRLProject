# Progress 4 IK baseline

## Setup

Download the ZIP of the `progress4-ik` branch and extract it, or use the
clone command in the [README](../README.md). For an existing clean checkout,
run `git fetch origin`, `git switch progress4-ik`, then `git pull --ff-only`.
Open the folder with `runProgress4IK.m` in MATLAB. Start with a fresh MATLAB
session if another copy of the project has already been added to the path.

The benchmark was run in MATLAB R2024b with Robotics System Toolbox,
Reinforcement Learning Toolbox and the Panda model for `loadrobot`.
The shared setup prints "training" because that mode configures the planner.
No policy is trained or loaded. The older C67 checkpoint is unused.

## Run

```matlab
trial = runProgress4IK(1);       % Quick demo in the MATLAB desktop
results = runProgress4IK();      % 30 cases, no graphics
disp(results)
writetable(results,"my-ik-results.csv")   % Optional local export
```

The red sphere is the obstacle, the yellow star is the target and the blue
line is the measured hand path. The title shows the step, position error
and outcome. The viewer is opened after simulation so drawing time is excluded.
If planning fails, a failure row is returned and there is no path to animate.

Use `trial = runProgress4IK(16);` for the close pass in the report. A number
from 1 through 30 can be supplied. The preceding cases are replayed without
graphics because one continuous random stream is used for planning. Later
cases therefore take longer to start. The full run is the timing benchmark.

## Controller and saved inputs

The baseline uses position-only MATLAB Robotics System Toolbox IK for the
`panda_hand` frame. It seeds the first solve with the measured start,
checks Cartesian error and goal collision, then independently plans a
joint-space RRT route around the supplied sphere. The planner rechecks every
executable subdivision with the fingers fixed. The controller clips and
normalizes the requested joint increments before sending them through the
same environment step function as the RL agents.

The evaluation bank contains only case inputs. Scenario generation can use
IK and RRT to establish feasibility, but its solved joint goals and routes
are excluded from the bank. Each controller should start with a fresh
`evaluation.replayScenarios` environment to replay case 1 first.

The official 30 inputs in `data/progress4-cases.mat` are the same set A used
for the frozen SAC C72 and TD3 comparison (evaluation seed 2027, planner
seed 314159). Only the IK controller is run by this entry point.

For separate experiments, `evaluation.generateScenarioBank(env, count, seed)`
can sample a new bank from a randomized environment. Keep the official input
file unchanged so that results can be compared case by case.

## Metrics

The recorded run reached 30/30 targets without collisions or joint-limit
violations. Case 16 took 119 steps with a final error of 1.53 cm. Timings
depend on hardware. Paths may differ across MATLAB or toolbox versions.
The original per-case results are in [the reference CSV](progress4-ik-results.csv).
For a quick check of clipping and the saved inputs without running the
planner, use `run("tests/testProgress4IK.m")` from the repository root.

- Final error is the Euclidean distance between the final hand position and
  the target. Success uses the simulator's 2 cm position tolerance.
- Joint-limit and collision columns record violations rejected by the
  simulator. A failed plan is recorded separately with zero executed steps.
- Mean and maximum absolute joint increments use the seven realized
  joint changes across executed steps. Squared action changes sum squared
  differences between consecutive normalized actions.
- Simulated time is the number of steps times 0.05 s. Episode wall time
  includes case reset, IK, RRT and simulator steps. IK has no training time.
