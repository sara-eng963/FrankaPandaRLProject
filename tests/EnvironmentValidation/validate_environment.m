%% Progress 2 - Environment Validation

clear;
clc;
close all;

%% 1. Validate step function
validationRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
run(fullfile(validationRoot,'tests','testStepFunction.m'));
run(fullfile(validationRoot,'tests','testTrainingEnvironment.m'));

%% 2. Validate scenario generation
run(fullfile(validationRoot,'tests','testEnvironment.m'));

%% 3. Final confirmation
fprintf('\n=== ENVIRONMENT VALIDATION PASSED ===\n');