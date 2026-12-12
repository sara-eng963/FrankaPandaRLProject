function report = runTD3ObstacleAvoidanceDemo(options)
%RUNTD3OBSTACLEAVOIDANCEDEMO Replay the validated planner in simulation.
%   Run a static-sphere detour and a matched reach with the sphere distant.
%   The demo replans from geometry and uses the existing episode viewer.
%   Pass Visualize=false for a headless comparison.

    arguments
        options.Visualize (1,1) logical = true
    end

    source = demoEnvironment();
    active = demoScene();
    distant = active;
    distant.center = [3;3;3];
    [activeRoute,activePlanning] = planTD3ReferenceRoutes(source,active,Seed=6239);
    [distantRoute,distantPlanning] = planTD3ReferenceRoutes(source,distant,Seed=7239);

    observer = [];
    if options.Visualize
        scripts = fileparts(fileparts(mfilename('fullpath')));
        addpath(fullfile(scripts,'Visualization'));
        observer = @showTransition;
    end
    activeResult = evaluateTD3WaypointPolicy(source,activeRoute,StepObserver=observer);
    distantResult = evaluateTD3WaypointPolicy(source,distantRoute);
    rollout = [activeResult;distantResult];
    planning = [activePlanning;distantPlanning];
    report = table(["Active sphere";"Distant sphere"],planning.Method,rollout.Success,rollout.Steps, ...
        1000*rollout.FinalDistance_m,1000*rollout.MinClearance_m,rollout.FailureCode, ...
        VariableNames={'Scene','Method','Success','Steps','GoalError_mm','MinClearance_mm','FailureCode'});
    disp(report);
    assert(all(report.Success),'TD3:DemoIncomplete','One or more demo reaches did not complete.');
end

function source = demoEnvironment()
    % Keep the setup dashboard out of the demo and preserve existing figures.
    dashboard = 'Franka Panda - Robot Setup & FK';
    existing = findall(groot,'Type','figure','Name',dashboard);
    visibility = get(groot,'DefaultFigureVisible');
    guard = onCleanup(@() restoreSetupFigures(existing,dashboard,visibility));
    set(groot,'DefaultFigureVisible','off');
    setup = TD3_Experiment(EnvironmentMode="diagnostic",Seed=5237);
    source = setup.env;
end

function restoreSetupFigures(existing,dashboard,visibility)
    set(groot,'DefaultFigureVisible',visibility);
    figures = findall(groot,'Type','figure','Name',dashboard);
    for figureHandle = figures(:).'
        if ~any(figureHandle==existing)
            delete(figureHandle);
        end
    end
end

function scene = demoScene()
    % Geometry from case 2 of the long-detour audit at scene seed 5237.
    q = [0.3745565949104879, -0.11258555493139855, -0.3569662482253664, ...
        -1.927685936171107, -0.5964399620365693, 2.239638667177091, ...
        -0.3405739250914076, 0.04, 0.04];
    target = [0.40306962610457897; -0.23992258484016632; 0.4888455407714726];
    center = [0.4708528850058749; -0.15774574147493906; 0.4934126127581431];
    scene = struct('q',q,'target',target,'center',center,'radius',0.05561845013173854);
end

function showTransition(before,after,done)
    pandaEpisodeViewer(viewerState(before),viewerState(after),done);
end

function values = viewerState(state)
    values = [state.q(1:7).';state.pEE(:);state.target(:);state.obstacle.Pose(1:3,4); ...
        state.obstacle.Radius;state.stepCount;state.failureCode];
end
