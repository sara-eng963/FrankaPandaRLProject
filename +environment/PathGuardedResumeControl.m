classdef PathGuardedResumeControl < handle
%PATHGUARDEDRESUMECONTROL Per-run best protection and supported custom termination.
% R2025b: rlTrainingOptions(StopTrainingCriteria="Custom", ...
% StopTrainingValue=@(trainingStats) control.shouldStop(trainingStats)).
% https://www.mathworks.com/help/releases/R2025b/reinforcement-learning/ref/rl.option.rltrainingoptions.html
% Evaluator calls observe AFTER saving its immutable complete-agent checkpoint.
% Baseline/final evaluations do not increment consecutive-evaluation counters.
    properties (Access=private)
        RunDirectory
        Budget
        Tracker
        BestRate = -Inf
        Selected = ""
        AnyLowStreak = 0
        MetricLowStreaks = [0 0 0]
        PeriodicEvaluations = 0
        StopRequested = false
        StopReason = ""
        History = struct('Source',{},'Periodic',{},'P50Active',{},'Fixed',{}, ...
            'Random',{},'P50Inactive',{},'Eligible',{},'Improved',{},'AnyLowStreak',{})
    end
    methods
        function self = PathGuardedResumeControl(runDirectory,budget,tracker)
            self.RunDirectory = runDirectory;
            self.Budget = budget;
            self.Tracker = tracker;
        end
        function observe(self,agent,pathTraining,source,isPeriodic)
            assessment = environment.PathGuardedResumeControl.assess(pathTraining);
            improved = assessment.Eligible && pathTraining.P50ActiveRate>self.BestRate;
            if improved
                % Serialize the complete agent before replacing the protected
                % file. All source evaluation files and starting.mat are kept.
                bestRate = pathTraining.P50ActiveRate;
                selected = string(source);
                selectionMetric = "P50ActiveRate";
                rngState = rng;
                pending = fullfile(self.RunDirectory,'protected_best.pending.mat');
                destination = fullfile(self.RunDirectory,'protected_best.mat');
                save(pending,'agent','pathTraining','bestRate','selected', ...
                    'selectionMetric','rngState','-v7.3');
                [ok,message] = movefile(pending,destination,'f');
                assert(ok,'SAC:ProtectedBestWrite','Could not replace protected best: %s',message);
                self.BestRate = bestRate;
                self.Selected = selected;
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
            if ~self.StopRequested
                if assessment.TargetReached
                    self.StopRequested = true;
                    self.StopReason = "P50 active >=38/40 with all retention requirements";
                elseif isPeriodic && self.AnyLowStreak>=2
                    self.StopRequested = true;
                    self.StopReason = "A retention measure below 80% at two consecutive evaluations";
                end
            end
            self.History(end+1) = struct('Source',string(source),'Periodic',logical(isPeriodic), ...
                'P50Active',assessment.P50Active,'Fixed',assessment.Fixed, ...
                'Random',assessment.Random,'P50Inactive',assessment.P50Inactive, ...
                'Eligible',assessment.Eligible,'Improved',improved,'AnyLowStreak',self.AnyLowStreak);
            guardState = self.snapshot();
            save(fullfile(self.RunDirectory,'guard_state.mat'),'guardState','-v7.3');
        end
        function flag = shouldStop(self,~)
            % Called by train via its documented one-input custom stop API.
            % The per-run tracker counts only NEW training interactions, so
            % counters saved inside the resumed agent cannot consume this budget.
            if ~self.StopRequested && self.Tracker.interactionCount()>=self.Budget
                self.StopRequested = true;
                self.StopReason = "Additional training interaction budget exhausted";
            end
            flag = self.StopRequested;
        end
        function state = snapshot(self)
            state = struct('BestRate',self.BestRate,'Selected',self.Selected, ...
                'ProtectedBestFile',string(fullfile(self.RunDirectory,'protected_best.mat')), ...
                'InteractionBudget',self.Budget,'AdditionalInteractions',self.Tracker.interactionCount(), ...
                'AnyLowStreak',self.AnyLowStreak,'MetricLowStreaks',self.MetricLowStreaks, ...
                'PeriodicEvaluations',self.PeriodicEvaluations,'StopRequested',self.StopRequested, ...
                'StopReason',self.StopReason,'History',self.History, ...
                'EligibilityCounts',[114 108 38],'RetentionCounts',[120 120 40], ...
                'LowRetentionRule',"Any retention metric below 80% on each of two consecutive periodic evaluations");
        end
    end
    methods (Static)
        function result = assess(report)
            assert(numel(report.Fixed.Success)==120 && numel(report.Random.Success)==120 && ...
                numel(report.Levels(2).Active.Success)==40 && numel(report.Levels(2).Inactive.Success)==40, ...
                'SAC:GuardEvaluation','Guard requires the complete P50 and reaching evaluations.');
            fixed = sum(report.Fixed.Success);
            random = sum(report.Random.Success);
            inactive = sum(report.Levels(2).Inactive.Success);
            active = sum(report.Levels(2).Active.Success);
            assert(report.P50ActiveRate==active/40,'P50 evaluation statistic is inconsistent.');
            eligible = fixed>=114 && random>=108 && inactive>=38;
            result = struct('P50Active',active,'Fixed',fixed,'Random',random,'P50Inactive',inactive, ...
                'Eligible',eligible,'TargetReached',eligible && active>=38, ...
                'LowRetention',[fixed<96 random<96 inactive<32]);
        end
        function eligible = isEligible(report)
            result = environment.PathGuardedResumeControl.assess(report);
            eligible = result.Eligible;
        end
    end
end
