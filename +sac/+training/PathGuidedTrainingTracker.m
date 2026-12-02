classdef PathGuidedTrainingTracker < handle
%PATHGUIDEDTRAININGTRACKER Per-run completed-episode outcomes, outside policy data.
% Enabled immediately before train, excluding environment construction checks.
% Evaluation uses static resets with no episode ID and cannot update records.
    properties (Access=private)
        Enabled = false
        InteractionLimit = Inf
        Interactions = 0
        CategoryNames = {'P25Active','P25Inactive','WorkspaceFixed','WorkspaceRandom'}
        Records = struct('ActiveObstacle',{},'RequestedFraction',{}, ...
            'InitialTargetDistance',{},'Completed',{},'Success',{},'Steps',{},'FailureCode',{}, ...
            'Category',{},'BudgetTruncated',{},'EpisodeReturn',{},'Interactions',{})
    end
    methods
        function self = PathGuidedTrainingTracker(categoryNames)
            % Existing curricula retain their original reporting categories.
            if nargin>0, self.CategoryNames=categoryNames; end
        end
        function begin(self,interactionLimit)
            assert(~self.Enabled,'Training tracking was already started.');
            if nargin>1
                validateattributes(interactionLimit,{'double'},{'scalar','integer','positive','finite'});
                self.InteractionLimit = interactionLimit;
            end
            self.Enabled = true;
        end
        function id = startEpisode(self,active,fraction,distance,category)
            id = 0;
            if ~self.Enabled, return; end
            if nargin<5
                category = "WorkspaceInactive";
                if active, category="PathActive"; end
            end
            id = numel(self.Records)+1;
            self.Records(id) = struct('ActiveObstacle',logical(active), ...
                'RequestedFraction',fraction,'InitialTargetDistance',distance, ...
                'Completed',false,'Success',false,'Steps',0,'FailureCode',NaN, ...
                'Category',string(category),'BudgetTruncated',false,'EpisodeReturn',0,'Interactions',0);
        end
        function assertCanStep(self)
            assert(self.Interactions<self.InteractionLimit, ...
                'SAC:PathInteractionBudget','No additional interaction is permitted after the budget.');
        end
        function reached = recordInteraction(self)
            self.Interactions = self.Interactions+1;
            reached = self.Interactions>=self.InteractionLimit;
        end
        function count = interactionCount(self)
            count = self.Interactions;
        end
        function recordReward(self,id,reward)
            % The adapter supplies its final reward, including the unchanged
            % joint-limit shaping term. No learning/replay APIs are involved.
            if ~self.Enabled || id==0, return; end
            self.Records(id).EpisodeReturn = self.Records(id).EpisodeReturn+reward;
            self.Records(id).Interactions = self.Records(id).Interactions+1;
        end
        function record = episodeRecord(self,id)
            assert(id>=1 && id<=numel(self.Records),'Invalid autonomous episode ID.');
            record = self.Records(id);
        end
        function finishEpisode(self,id,state)
            if ~self.Enabled || id==0 || self.Records(id).Completed, return; end
            truncated = isfield(state,'pathTrainingBudgetTruncated') && state.pathTrainingBudgetTruncated;
            self.Records(id).BudgetTruncated = truncated;
            self.Records(id).Completed = ~truncated;
            self.Records(id).Success = state.failureCode==0 && ...
                norm(state.target-state.pEE)<=state.params.positionTolerance;
            self.Records(id).Steps = state.stepCount;
            self.Records(id).FailureCode = state.failureCode;
        end
        function report = snapshot(self)
            records = self.Records;
            complete = [records.Completed];
            active = [records.ActiveObstacle];
            categories = strings(size(complete));
            if ~isempty(records), categories=[records.Category]; end
            report = struct('Episodes',records,'StartedEpisodes',numel(records), ...
                'CompletedEpisodes',sum(complete),'IncompleteEpisodes',sum(~complete), ...
                'Interactions',self.Interactions,'InteractionLimit',self.InteractionLimit, ...
                'Active',self.summarize(records(complete & active)), ...
                'Inactive',self.summarize(records(complete & ~active)), ...
                'P50Active',self.summarize(records(complete & (categories=="P50Active"))), ...
                'P50Inactive',self.summarize(records(complete & (categories=="P50Inactive"))), ...
                'WorkspaceInactive',self.summarize(records(complete & (categories=="WorkspaceInactive"))));
            % Preserve the historical aggregates while reporting every selected
            % curriculum category separately (C15 adds both P50 categories).
            names = self.CategoryNames;
            for i = 1:numel(names)
                matching = categories==string(names{i});
                summary = self.summarize(records(complete & matching));
                summary.StartedCount = sum(matching);
                summary.IncompleteCount = sum(matching & ~complete);
                summary.TotalInteractions = sum([records(matching).Interactions]);
                summary.EpisodeFraction = NaN;
                summary.InteractionFraction = NaN;
                if ~isempty(records), summary.EpisodeFraction=sum(matching)/numel(records); end
                if self.Interactions>0
                    summary.InteractionFraction = summary.TotalInteractions/self.Interactions;
                end
                report.(names{i}) = summary;
            end
            % Every rate excludes unfinished episodes, including a final episode
            % cut short by the configured interaction-step budget.
        end
    end
    methods (Static,Access=private)
        function summary = summarize(records)
            count = numel(records);
            successes = sum([records.Success]);
            rate = NaN; meanSteps = NaN; meanReturn = NaN;
            if count>0
                rate = successes/count;
                meanReturn = mean([records.EpisodeReturn]);
            end
            if successes>0, meanSteps = mean([records([records.Success]).Steps]); end
            summary = struct('Count',count,'Successes',successes,'SuccessRate',rate, ...
                'Collisions',sum([records.FailureCode]==3), ...
                'JointLimitFailures',sum([records.FailureCode]==2), ...
                'Timeouts',sum([records.FailureCode]==4),'MeanSuccessfulSteps',meanSteps, ...
                'MeanReturn',meanReturn);
        end
    end
end
