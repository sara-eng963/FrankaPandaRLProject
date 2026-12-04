classdef C14TrainingControl < handle
%C14TRAININGCONTROL Protect P25 best and stop via the supported custom API.
% The evaluator saves a complete immutable snapshot BEFORE calling observe.
% Only eligible strict P25 improvements may replace this run's protected best.
    properties (Access=private)
        RunDirectory
        Budget
        Tracker
        BestRate = -Inf
        Selected = ""
        AnyLowStreak = 0
        MetricLowStreaks = [0 0 0] % Fixed, Random, P25Inactive.
        PeriodicEvaluations = 0
        StopRequested = false
        StopReason = ""
        StopKind = ""
        History = struct('Source',{},'Periodic',{},'P25Active',{},'Fixed',{}, ...
            'Random',{},'P25Inactive',{},'Eligible',{},'Improved',{}, ...
            'AnyLowStreak',{},'MetricLowStreaks',{})
    end
    methods
        function self = C14TrainingControl(runDirectory,budget,tracker)
            self.RunDirectory = runDirectory;
            self.Budget = budget;
            self.Tracker = tracker;
        end
        function observe(self,~,pathTraining,source,isPeriodic)
            assessment = sac.training.C14TrainingControl.assess(pathTraining);
            improved = assessment.Eligible && pathTraining.P25ActiveRate>self.BestRate;
            if improved
                selected = string(source);
                bestRate = pathTraining.P25ActiveRate;
                selectionMetric = "P25ActiveRate";
                rngState = rng;
                original = fullfile(self.RunDirectory,selected);
                pending = fullfile(self.RunDirectory,'protected_best.pending.mat');
                destination = fullfile(self.RunDirectory,'protected_best.mat');
                assert(isfile(original) && ~isfile(pending),'SAC:C14Protection', ...
                    'Expected an immutable candidate checkpoint and a free pending path.');
                % Copy the already saved COMPLETE agent; do not reconstruct or
                % reserialize its optimizers/replay to perform best selection.
                [ok,message] = copyfile(original,pending);
                assert(ok,'SAC:C14Protection','Could not stage protected best: %s',message);
                save(pending,'selected','bestRate','selectionMetric','pathTraining','rngState','-append');
                [ok,message] = movefile(pending,destination,'f');
                assert(ok,'SAC:C14Protection','Could not protect eligible best: %s',message);
                self.Selected = selected;
                self.BestRate = bestRate;
            end
            if isPeriodic
                self.PeriodicEvaluations = self.PeriodicEvaluations+1;
                self.MetricLowStreaks = (self.MetricLowStreaks+1).*assessment.LowRetention;
                if any(assessment.LowRetention)
                    self.AnyLowStreak = self.AnyLowStreak+1;
                else
                    self.AnyLowStreak = 0;
                end
            end
            if assessment.TargetReached
                % A qualifying final evaluation also records success if the
                % interaction budget ended between scheduled evaluations.
                self.StopRequested = true;
                self.StopKind = "success";
                self.StopReason = "P25 active >=38/40 with all selection requirements";
            elseif ~self.StopRequested && isPeriodic && self.AnyLowStreak>=2
                self.StopRequested = true;
                self.StopKind = "protective";
                self.StopReason = "A reaching benchmark below 80% at two consecutive evaluations";
            end
            self.History(end+1) = struct('Source',string(source),'Periodic',logical(isPeriodic), ...
                'P25Active',assessment.P25Active,'Fixed',assessment.Fixed, ...
                'Random',assessment.Random,'P25Inactive',assessment.P25Inactive, ...
                'Eligible',assessment.Eligible,'Improved',improved, ...
                'AnyLowStreak',self.AnyLowStreak,'MetricLowStreaks',self.MetricLowStreaks);
            guardState = self.snapshot();
            save(fullfile(self.RunDirectory,'guard_state.mat'),'guardState','-v7.3');
        end
        function flag = shouldStop(self,~)
            % Only NEW autonomous interactions consume the additional budget.
            % Loaded replay length and resumed trainer counters are irrelevant.
            if ~self.StopRequested && self.Tracker.interactionCount()>=self.Budget
                self.StopRequested = true;
                self.StopKind = "budget";
                self.StopReason = "100000 additional autonomous interactions exhausted";
            end
            flag = self.StopRequested;
        end
        function state = snapshot(self)
            state = struct('BestRate',self.BestRate,'Selected',self.Selected, ...
                'ProtectedBestFile',string(fullfile(self.RunDirectory,'protected_best.mat')), ...
                'ProtectedStartingFile',string(fullfile(self.RunDirectory,'protected_start.mat')), ...
                'InteractionBudget',self.Budget,'AdditionalInteractions',self.Tracker.interactionCount(), ...
                'AnyLowStreak',self.AnyLowStreak,'MetricLowStreaks',self.MetricLowStreaks, ...
                'PeriodicEvaluations',self.PeriodicEvaluations,'StopRequested',self.StopRequested, ...
                'StopReason',self.StopReason,'StopKind',self.StopKind, ...
                'Successful',self.StopKind=="success",'History',self.History, ...
                'EligibilityCounts',[114 108 38],'RetentionCounts',[120 120 40], ...
                'RetentionNames',["Fixed","Random","P25Inactive"], ...
                'LowRetentionCounts',[96 96 32],'SuccessTargetCount',38, ...
                'LowRetentionRule',"Any retention metric below 80% on each of two consecutive periodic evaluations");
        end
    end
    methods (Static)
        function result = assess(report)
            assert(numel(report.Fixed.Success)==120 && numel(report.Random.Success)==120 && ...
                numel(report.Levels(1).Active.Success)==40 && ...
                numel(report.Levels(1).Inactive.Success)==40, ...
                'SAC:C14Evaluation','C14 requires complete P25 and reaching benchmarks.');
            fixed = sum(report.Fixed.Success);
            random = sum(report.Random.Success);
            inactive = sum(report.Levels(1).Inactive.Success);
            active = sum(report.Levels(1).Active.Success);
            assert(report.P25ActiveRate==active/40,'SAC:C14Evaluation','Inconsistent P25 statistic.');
            eligible = inactive>=38 && fixed>=114 && random>=108;
            result = struct('P25Active',active,'Fixed',fixed,'Random',random,'P25Inactive',inactive, ...
                'Eligible',eligible,'TargetReached',eligible && active>=38, ...
                'LowRetention',[fixed<96 random<96 inactive<32]);
        end
        function eligible = isEligible(report)
            assessment = sac.training.C14TrainingControl.assess(report);
            eligible = assessment.Eligible;
        end
    end
end
