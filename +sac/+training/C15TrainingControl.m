classdef C15TrainingControl < handle
%C15TRAININGCONTROL Confirm native stochastic eligibility before best selection.
% Immutable complete-agent snapshots supply every protected-best replacement.
    properties (Access=private)
        RunDirectory
        Budget
        Tracker
        BestRate = -Inf
        Selected = ""
        AnyLowStreak = 0
        MetricLowStreaks = [0 0 0] % Existing C14 monitors: Fixed, Random, P25Inactive.
        PeriodicEvaluations = 0
        StopRequested = false
        StopKind = ""
        StopReason = ""
        History = struct('Source',{},'Periodic',{},'Confirmed',{}, ...
            'P25ActiveRate',{},'P50ActiveRate',{},'RetentionRates',{}, ...
            'Eligible',{},'Improved',{},'AnyLowStreak',{},'MetricLowStreaks',{})
    end
    methods
        function self = C15TrainingControl(runDirectory,budget,tracker)
            self.RunDirectory = runDirectory;
            self.Budget = budget;
            self.Tracker = tracker;
        end
        function observe(self,evaluation,source,isPeriodic)
            report = evaluation.Primary;
            assessment = sac.training.C15TrainingControl.assess(report);
            confirmed = evaluation.HasConfirmation && report.Repetitions==5;
            eligible = confirmed && assessment.Eligible;
            improved = eligible && assessment.P50ActiveRate>self.BestRate;
            if improved
                selected = string(source); bestRate = assessment.P50ActiveRate;
                selectionMetric = "NativeStochasticConfirmedP50ActiveRate";
                pathTraining = report; rngState = rng;
                original = fullfile(self.RunDirectory,selected);
                pending = fullfile(self.RunDirectory,'protected_best.pending.mat');
                destination = fullfile(self.RunDirectory,'protected_best.mat');
                assert(isfile(original) && ~isfile(pending),'SAC:C15Protection', ...
                    'Expected an immutable complete candidate and a free staging path.');
                [ok,message] = copyfile(original,pending);
                assert(ok,'SAC:C15Protection','Could not stage protected best: %s',message);
                save(pending,'selected','bestRate','selectionMetric','pathTraining','rngState','-append');
                [ok,message] = movefile(pending,destination,'f');
                assert(ok,'SAC:C15Protection','Could not protect confirmed best: %s',message);
                self.Selected = selected; self.BestRate = bestRate;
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
            if eligible && assessment.P50ActiveRate>=0.95
                self.StopRequested = true; self.StopKind = "success";
                self.StopReason = "Confirmed stochastic P50 active >=95% with P25/reaching retention";
            elseif ~self.StopRequested && isPeriodic && self.AnyLowStreak>=2
                self.StopRequested = true; self.StopKind = "protective";
                self.StopReason = "A monitored reaching benchmark below 80% at two consecutive evaluations";
            end
            self.History(end+1) = struct('Source',string(source),'Periodic',logical(isPeriodic), ...
                'Confirmed',confirmed,'P25ActiveRate',assessment.P25ActiveRate, ...
                'P50ActiveRate',assessment.P50ActiveRate,'RetentionRates',assessment.RetentionRates, ...
                'Eligible',eligible,'Improved',improved,'AnyLowStreak',self.AnyLowStreak, ...
                'MetricLowStreaks',self.MetricLowStreaks);
            guardState = self.snapshot();
            save(fullfile(self.RunDirectory,'guard_state.mat'),'guardState','-v7.3');
        end
        function flag = shouldStop(self,~)
            if ~self.StopRequested && self.Tracker.interactionCount()>=self.Budget
                self.StopRequested = true; self.StopKind = "budget";
                self.StopReason = "100000 additional autonomous interactions exhausted";
            end
            flag = self.StopRequested;
        end
        function state = snapshot(self)
            protectedBest = "";
            if strlength(self.Selected)>0
                protectedBest = string(fullfile(self.RunDirectory,'protected_best.mat'));
            end
            state = struct('BestRate',self.BestRate,'Selected',self.Selected, ...
                'SelectionFound',strlength(self.Selected)>0,'ProtectedBestFile',protectedBest, ...
                'ProtectedStartingFile',string(fullfile(self.RunDirectory,'protected_start.mat')), ...
                'InteractionBudget',self.Budget,'AdditionalInteractions',self.Tracker.interactionCount(), ...
                'AnyLowStreak',self.AnyLowStreak,'MetricLowStreaks',self.MetricLowStreaks, ...
                'PeriodicEvaluations',self.PeriodicEvaluations,'StopRequested',self.StopRequested, ...
                'StopReason',self.StopReason,'StopKind',self.StopKind, ...
                'Successful',self.StopKind=="success",'History',self.History, ...
                'SelectionMetric',"NativeStochasticConfirmedP50ActiveRate", ...
                'EligibilityNames',["P25Active","Fixed","Random"], ...
                'EligibilityRates',[0.90 0.95 0.90],'ConfirmationRepetitions',5, ...
                'RetentionNames',["Fixed","Random","P25Inactive"], ...
                'LowRetentionRate',0.80,'SuccessTargetRate',0.95, ...
                'LowRetentionRule',"Any monitored reaching metric below 80% at each of two consecutive periodic evaluations; confirmation replaces its screen, never counts as a second evaluation");
        end
    end
    methods (Static)
        function assessment = assess(report)
            assert(string(report.Policy)=="Stochastic" && any(report.Repetitions==[1 5]) && ...
                numel(report.Levels)==4,'SAC:C15Evaluation','Selection requires native stochastic results.');
            repetitions = report.Repetitions;
            assert(numel(report.Fixed.Success)==120*repetitions && ...
                numel(report.Random.Success)==120*repetitions, ...
                'SAC:C15Evaluation','Incomplete reaching evaluation.');
            for level = 1:4
                assert(numel(report.Levels(level).Active.Success)==40*repetitions && ...
                    numel(report.Levels(level).Inactive.Success)==40*repetitions, ...
                    'SAC:C15Evaluation','Incomplete saved obstacle validation bank.');
            end
            p25 = mean(report.Levels(1).Active.Success);
            p50 = mean(report.Levels(2).Active.Success);
            fixed = mean(report.Fixed.Success); randomized = mean(report.Random.Success);
            retention = [fixed randomized mean(report.Levels(1).Inactive.Success)];
            assert(report.P25ActiveRate==p25 && report.P50ActiveRate==p50 && ...
                report.FixedRate==fixed && report.RandomRate==randomized, ...
                'SAC:C15Evaluation','Inconsistent benchmark rates.');
            assessment = struct('P25ActiveRate',p25,'P50ActiveRate',p50, ...
                'RetentionRates',retention,'Eligible',p25>=0.90 && fixed>=0.95 && randomized>=0.90, ...
                'LowRetention',retention<0.80);
        end
    end
end
