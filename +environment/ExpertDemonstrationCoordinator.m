classdef ExpertDemonstrationCoordinator < handle
%EXPERTDEMONSTRATIONCOORDINATOR Failed-task expert queue, outside live episode state.
% Public R2025b interfaces: FileLogger.EpisodeFinishedFcn, validateExperience,
% append(agent.ExperienceBuffer,batch), allExperiences. Serial training only.
% The logger EXECUTES/QUEUES a demo after episode completion. Insertion occurs
% at the next training reset (or after train returns), never during evaluation
% or a policy step. This avoids assuming logger/learner/evaluator callback order.
    properties (Access=private)
        Enabled = false
        Agent
        Tracker
        Base
        Current = []
        Pending = []
        Records = struct('AutonomousEpisode',{},'Success',{},'FailureCode',{}, ...
            'Collision',{},'JointLimitFailure',{},'Timeout',{},'MaxNormalizedAction',{}, ...
            'ExperienceCount',{},'EpisodeReturn',{},'FinalTargetError',{}, ...
            'ActionSubdivisions',{},'RouteEndedWithoutSuccess',{},'Injected',{})
        CallbackCount = 0
        SuccessfulAutonomousSkipped = 0
        TruncatedAutonomousSkipped = 0
        InjectedExperiences = 0
    end
    methods
        function configure(self,agent,base)
            assert(isa(agent,'handle') && isa(agent.ExperienceBuffer,'rl.replay.rlReplayMemory'), ...
                'SAC:ExpertIntegrationUnsupported', ...
                'Expert integration requires a live handle SAC agent with its original uniform rlReplayMemory.');
            self.Agent = agent;
            self.Tracker = base.pathTrainingTracker;
            self.Base = struct('robot',base.robot,'eeFrame',base.eeFrame,'params',base.params);
        end
        function enable(self)
            assert(~isempty(self.Agent),'Expert coordinator was not bound to the live training agent.');
            self.Enabled = true;
        end
        function value = isEnabled(self)
            value = self.Enabled;
        end
        function beforeTrainingReset(self)
            if ~self.Enabled, return; end
            assert(isempty(self.Current),'SAC:ExpertIntegrationUnsupported', ...
                'Next reset arrived before EpisodeFinishedFcn consumed the original expert scene.');
            self.flushPending();
        end
        function rememberEpisode(self,scene,suffix,id,initialObservation)
            if ~self.Enabled, return; end
            assert(isempty(self.Current) && isempty(self.Pending),'Unprocessed expert episode data.');
            scene.InitialObservation = initialObservation;
            self.Current = struct('Scene',scene,'Suffix',suffix,'EpisodeID',id);
        end
        function dataToLog = episodeFinished(self,data)
            dataToLog = struct('Expert',self.snapshot());
            if ~self.Enabled, return; end
            assert(isa(data.Agent,'handle') && isscalar(data.Agent) && data.Agent==self.Agent, ...
                'SAC:ExpertIntegrationUnsupported','Logger supplied a copied/different agent; replay insertion is unsafe.');
            self.CallbackCount = self.CallbackCount+1;
            if isempty(self.Current)
                dataToLog.Expert = self.snapshot();
                return; % Inactive/retention category.
            end
            current = self.Current;
            record = self.Tracker.episodeRecord(current.EpisodeID);
            assert(record.Completed || record.BudgetTruncated,'SAC:ExpertIntegrationUnsupported', ...
                'Episode logger ran before the autonomous episode completed.');
            assert(isstruct(data.Experience) && ~isempty(data.Experience) && ...
                isequaln(data.Experience(1).Observation,{current.Scene.InitialObservation}), ...
                'SAC:ExpertIntegrationUnsupported','Logger experience does not match the original expert episode.');
            if record.Success
                self.SuccessfulAutonomousSkipped = self.SuccessfulAutonomousSkipped+1;
            elseif record.BudgetTruncated
                self.TruncatedAutonomousSkipped = self.TruncatedAutonomousSkipped+1;
            else
                assert(record.ActiveObstacle && record.Category=="P50Active", ...
                    'Expert execution is restricted to failed active P50 training episodes.');
                previousRng = rng;
                guard = onCleanup(@() rng(previousRng));
                interactions = self.Tracker.interactionCount();
                [batch,statistics] = environment.executeExpertDemonstration( ...
                    self.Base,current.Scene,current.Suffix);
                assert(self.Tracker.interactionCount()==interactions, ...
                    'Demonstration changed the autonomous interaction counter.');
                entry = struct('AutonomousEpisode',current.EpisodeID);
                fields = fieldnames(statistics);
                for k = 1:numel(fields), entry.(fields{k})=statistics.(fields{k}); end
                entry.Injected = false;
                self.Records(end+1) = entry;
                if statistics.Success
                    validateExperience(self.Agent.ExperienceBuffer,batch);
                    assert(isempty(self.Pending),'Unflushed successful demonstration.');
                    self.Pending = struct('Batch',batch,'FailedAutonomous',data.Experience, ...
                        'RecordIndex',numel(self.Records));
                end
            end
            self.Current = [];
            dataToLog = struct('Expert',self.snapshot());
        end
        function finishTraining(self)
            % train has returned, so its learner can no longer race an append.
            assert(isempty(self.Current),'SAC:ExpertIntegrationUnsupported', ...
                'train returned without the final expert EpisodeFinishedFcn callback.');
            self.flushPending();
            self.Enabled = false;
        end
        function abort(self)
            self.Enabled = false; % Preserve queued data in the interrupted snapshot.
        end
        function result = snapshot(self)
            records = self.Records;
            maximumAction = 0;
            if ~isempty(records), maximumAction=max([records.MaxNormalizedAction]); end
            result = struct('ExecutedDemonstrations',numel(records), ...
                'SuccessfulDemonstrations',sum([records.Success]), ...
                'InjectedDemonstrations',sum([records.Injected]), ...
                'InjectedExperiences',self.InjectedExperiences, ...
                'GeneratedExperiences',sum([records.ExperienceCount]), ...
                'Collisions',sum([records.Collision]),'JointLimitFailures',sum([records.JointLimitFailure]), ...
                'MaxNormalizedAction',maximumAction, ...
                'SuccessfulAutonomousSkipped',self.SuccessfulAutonomousSkipped, ...
                'TruncatedAutonomousSkipped',self.TruncatedAutonomousSkipped, ...
                'EpisodeCallbacks',self.CallbackCount,'Records',records);
            result.Pending = self.Pending;
            result.Current = self.Current;
        end
    end
    methods (Access=private)
        function flushPending(self)
            if isempty(self.Pending), return; end
            pending = self.Pending;
            buffer = self.Agent.ExperienceBuffer;
            assert(buffer.MaxLength>=numel(pending.Batch)+numel(pending.FailedAutonomous), ...
                'SAC:ExpertIntegrationUnsupported','Replay capacity cannot retain the failed episode and complete demo together.');
            % Do not assume undocumented logger/learner ordering or ring-buffer
            % enumeration order. Confirm all original failed transitions are
            % committed before inserting, using only public replay-buffer APIs.
            self.assertFailedPresent(buffer,pending.FailedAutonomous);
            validateExperience(buffer,pending.Batch);
            lengthBefore = buffer.Length;
            append(buffer,pending.Batch); % One complete, already-successful episode.
            assert(buffer.Length==min(buffer.MaxLength,lengthBefore+numel(pending.Batch)), ...
                'SAC:ExpertIntegrationUnsupported','Replay append length was inconsistent.');
            self.assertFailedPresent(buffer,pending.FailedAutonomous);
            self.Records(pending.RecordIndex).Injected = true;
            self.InjectedExperiences = self.InjectedExperiences+numel(pending.Batch);
            self.Pending = [];
        end
    end
    methods (Static,Access=private)
        function assertFailedPresent(buffer,failed)
            stored = allExperiences(buffer);
            original = environment.ExpertDemonstrationCoordinator.rows(failed);
            actual = environment.ExpertDemonstrationCoordinator.rows(stored);
            assert(all(ismember(original,actual,'rows')), ...
                'SAC:ExpertIntegrationUnsupported', ...
                ['Failed SAC transitions are not committed/retained in the public replay buffer. ' ...
                 'This train/logger interface cannot safely support expert insertion.']);
        end
        function values = rows(experiences)
            count = numel(experiences);
            if count==0, values=zeros(0,37); return; end
            observations = [experiences.Observation];
            actions = [experiences.Action];
            nextObservations = [experiences.NextObservation];
            assert(iscell(observations) && numel(observations)==count && ...
                iscell(actions) && numel(actions)==count && ...
                iscell(nextObservations) && numel(nextObservations)==count && ...
                all(cellfun(@numel,observations)==14) && all(cellfun(@numel,actions)==7) && ...
                all(cellfun(@numel,nextObservations)==14), ...
                'SAC:ExpertIntegrationUnsupported','Unexpected replay experience layout.');
            values = [reshape(double(cat(2,observations{:})),14,count); ...
                reshape(double(cat(2,actions{:})),7,count); ...
                reshape(double([experiences.Reward]),1,count); ...
                reshape(double(cat(2,nextObservations{:})),14,count); ...
                reshape(double([experiences.IsDone]),1,count)].';
        end
    end
end
