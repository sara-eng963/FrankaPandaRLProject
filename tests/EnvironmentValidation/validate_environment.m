%% Progress 2 - Environment Validation

clear;
clc;
close all;

%% 1. Validate step function
run("../testStepFunction.m");

%% 2. Validate scenario generation
run("../testEnvironment.m");

%% 3. Final confirmation
fprintf('\n=== ENVIRONMENT VALIDATION PASSED ===\n');