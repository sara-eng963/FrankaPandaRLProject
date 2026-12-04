classdef C16TrainingControl < handle
%C16TRAININGCONTROL Protect confirmed P100 best under all retention constraints.
    properties (Access=private)
        RunDirectory
        Budget
        Tracker
        EvaluationFrequency
        MonitoredReachingBenchmarks
        BestRate = -Inf
        Selected = ""
        AnyLowStreak = 0
        MetricLowStreaks
        PeriodicEvaluations = 0
        LastEvaluationCompletedEpisodes = 0
        StopRequested = false
        StopKind = ""
        StopReason = ""
        History = struct('Source',{},'Periodic',{},'CompletedEpisodes',{},'Confirmed',{}, ...
            'ActiveRates',{},'ReachingRates',{},'MonitoredReachingRates',{}, ...
            'Eligible',{},'Improved',{},'AnyLowStreak',{},'MetricLowStreaks',{})
    end
    methods
        function self = C16TrainingControl(runDirectory,budget,tracker,protocol)
            self.RunDirectory = runDirectory; self.Budget = budget; self.Tracker = tracker;
            self.EvaluationFrequency = protocol.EvaluationFrequency;
            self.MonitoredReachingBenchmarks = protocol.MonitoredReachingBenchmarks;
            self.MetricLowStreaks = zeros(size(self.MonitoredReachingBenchmarks));
        end
        function due = evaluationDue(self)
            outcomes = self.Tracker.snapshot();
            due = outcomes.CompletedEpisodes>= ...
                self.LastEvaluationCompletedEpisodes+self.EvaluationFrequency;
        end
        function [confirm,reason] = shouldConfirm(self,screen)
            assessment = sac.training.C16TrainingControl.assess(screen,self.MonitoredReachingBenchmarks);
            promising = assessment.Eligible && assessment.ActiveRates(4)>=self.BestRate;
            potentialSuccess = assessment.ActiveRates(4)>=0.90;
            confirm = promising || potentialSuccess;
            reason = "screen did not suggest an eligible P100 improvement";
            if promising, reason="screen suggests an eligible P100 improvement or tie"; end
            if potentialSuccess, reason="potential P100 success requires five-repetition confirmation"; end
        end
        function observe(self,evaluation,source,isPeriodic)
            report = evaluation.Primary;
            assessment = sac.training.C16TrainingControl.assess(report,self.MonitoredReachingBenchmarks);
            confirmed = evaluation.HasConfirmation && report.Repetitions==5;
            eligible = confirmed && assessment.Eligible;
            improved = eligible && assessment.ActiveRates(4)>self.BestRate;
            if improved
                selected = string(source); bestRate = assessment.ActiveRates(4);
                selectionMetric = "NativeStochasticConfirmedP100ActiveRate";
                pathTraining = report; rngState = rng;
                original = fullfile(self.RunDirectory,selected);
                pending = fullfile(self.RunDirectory,'protected_best.pending.mat');
                destination = fullfile(self.RunDirectory,'protected_best.mat');
                assert(isfile(original) && ~isfile(pending),'SAC:C16Protection', ...
                    'Expected an immutable complete checkpoint and a free staging path.');
                [ok,message] = copyfile(original,pending);
                assert(ok,'SAC:C16Protection','Could not stage confirmed best: %s',message);
                save(pending,'selected','bestRate','selectionMetric','pathTraining','rngState','-append');
                [ok,message] = movefile(pending,destination,'f');
                assert(ok,'SAC:C16Protection','Could not protect confirmed best: %s',message);
                self.Selected = selected; self.BestRate = bestRate;
            end
            outcomes = self.Tracker.snapshot();
            if isPeriodic
                assert(self.evaluationDue() && ...
                    outcomes.CompletedEpisodes==self.LastEvaluationCompletedEpisodes+self.EvaluationFrequency, ...
                    'SAC:C16Evaluation','Periodic evaluation must occur every 250 completed training episodes.');
                self.PeriodicEvaluations = self.PeriodicEvaluations+1;
                self.LastEvaluationCompletedEpisodes = outcomes.CompletedEpisodes;
                self.MetricLowStreaks = (self.MetricLowStreaks+1).*assessment.LowRetention;
                if any(assessment.LowRetention)
                    self.AnyLowStreak = self.AnyLowStreak+1;
                else
                    self.AnyLowStreak = 0;
                end
            end
            if eligible && assessment.ActiveRates(4)>=0.90
                self.StopRequested = true; self.StopKind = "success";
                self.StopReason = "Confirmed stochastic P100 active >=90% with all five retention requirements";
            elseif ~self.StopRequested && isPeriodic && self.AnyLowStreak>=2
                self.StopRequested = true; self.StopKind = "protective";
                self.StopReason = "A monitored reaching benchmark below 80% at two consecutive evaluations";
            end
            self.History(end+1) = struct('Source',string(source),'Periodic',logical(isPeriodic), ...
                'CompletedEpisodes',outcomes.CompletedEpisodes,'Confirmed',confirmed, ...
                'ActiveRates',assessment.ActiveRates,'ReachingRates',assessment.ReachingRates, ...
                'MonitoredReachingRates',assessment.MonitoredReachingRates, ...
                'Eligible',eligible,'Improved',improved,'AnyLowStreak',self.AnyLowStreak, ...
                'MetricLowStreaks',self.MetricLowStreaks);
            guardState = self.snapshot();
            save(fullfile(self.RunDirectory,'guard_state.mat'),'guardState','-v7.3');
        end
        function stop = shouldStop(self,~)
            if ~self.StopRequested && self.Tracker.interactionCount()>=self.Budget
                self.StopRequested = true; self.StopKind = "budget";
                self.StopReason = "100000 additional autonomous interactions exhausted";
            end
            stop = self.StopRequested;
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
                'PeriodicEvaluations',self.PeriodicEvaluations, ...
                'EvaluationFrequency',self.EvaluationFrequency, ...
                'LastEvaluationCompletedEpisodes',self.LastEvaluationCompletedEpisodes, ...
                'AnyLowStreak',self.AnyLowStreak,'MetricLowStreaks',self.MetricLowStreaks, ...
                'StopRequested',self.StopRequested,'StopKind',self.StopKind,'StopReason',self.StopReason, ...
                'Successful',self.StopKind=="success",'History',self.History, ...
                'SelectionMetric',"NativeStochasticConfirmedP100ActiveRate", ...
                'EligibilityNames',["P25Active","P50Active","P75Active","Fixed","Random"], ...
                'EligibilityRates',[0.90 0.85 0.70 0.95 0.90],'ConfirmationRepetitions',5, ...
                'RetentionNames',self.MonitoredReachingBenchmarks, ...
                'LowRetentionRate',0.80,'SuccessTargetRate',0.90, ...
                'LowRetentionRule',"Any monitored reaching benchmark below 80% at each of two consecutive periodic evaluations; confirmation replaces its screen and is not a second evaluation");
        end
    end
    methods (Static)
        function assessment = assess(report,monitoredNames)
            assert(string(report.Policy)=="Stochastic" && any(report.Repetitions==[1 5]) && ...
                numel(report.Levels)==4,'SAC:C16Evaluation','Expected native stochastic validation.');
            assert(numel(report.Fixed.Success)==120*report.Repetitions && ...
                numel(report.Random.Success)==120*report.Repetitions, ...
                'SAC:C16Evaluation','Incomplete reaching benchmark.');
            active = zeros(1,4); inactive = zeros(1,4);
            for level = 1:4
                assert(numel(report.Levels(level).Active.Success)==40*report.Repetitions && ...
                    numel(report.Levels(level).Inactive.Success)==40*report.Repetitions, ...
                    'SAC:C16Evaluation','Incomplete saved validation bank.');
                active(level) = mean(report.Levels(level).Active.Success);
                inactive(level) = mean(report.Levels(level).Inactive.Success);
            end
            reaching = [mean(report.Fixed.Success) mean(report.Random.Success)];
            rates = struct('Fixed',reaching(1),'Random',reaching(2), ...
                'P25Inactive',inactive(1),'P50Inactive',inactive(2), ...
                'P75Inactive',inactive(3),'P100Inactive',inactive(4));
            monitored = zeros(size(monitoredNames));
            for i = 1:numel(monitoredNames)
                assert(isfield(rates,monitoredNames(i)),'SAC:C16Evaluation','Unknown monitored reaching benchmark.');
                monitored(i) = rates.(monitoredNames(i));
            end
            assert(isequal([report.P25ActiveRate report.P50ActiveRate report.P75ActiveRate report.P100ActiveRate],active) && ...
                isequal([report.FixedRate report.RandomRate],reaching), ...
                'SAC:C16Evaluation','Inconsistent reported success rates.');
            assessment = struct('ActiveRates',active,'ReachingRates',reaching, ...
                'MonitoredReachingRates',monitored,'LowRetention',monitored<0.80, ...
                'Eligible',all(active(1:3)>=[0.90 0.85 0.70]) && all(reaching>=[0.95 0.90]));
        end
    end
end
