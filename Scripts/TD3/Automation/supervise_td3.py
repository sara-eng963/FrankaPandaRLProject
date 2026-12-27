"""Run one bounded check of a TD3 baseline and its validation experiments."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import msvcrt
from pathlib import Path
import re
import subprocess
import time


EPISODE = re.compile(rb"Episode:\s+(\d+)/\d+[^\r\n]*?Step Count:\s*(\d+)")
CHECKPOINT = re.compile(r"Agent(\d+)\.mat\Z")
PRESETS = ("lower-exploration", "higher-discount")
NO_WINDOW = subprocess.CREATE_NO_WINDOW


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


@contextmanager
def monitor_lock(directory):
    with (directory / "supervisor.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def matlab_commands():
    command = (
        "[Console]::OutputEncoding = [Text.Encoding]::UTF8; "
        "ConvertTo-Json -Compress -InputObject "
        "@(Get-CimInstance Win32_Process -Filter \"Name = 'MATLAB.exe'\" | "
        "ForEach-Object { $_.CommandLine })"
    )
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
        check=True, capture_output=True, encoding="utf-8", timeout=20, creationflags=NO_WINDOW,
    )
    return [line.casefold() for line in json.loads(result.stdout) if line]


def last_episode(path):
    if not path.is_file():
        return (0, 0)
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - 65536))
        matches = list(EPISODE.finditer(handle.read()))
    return tuple(map(int, matches[-1].groups())) if matches else (0, 0)


def checkpoint_episode(path):
    return int(CHECKPOINT.fullmatch(path.name).group(1))


def constraint_failures(metrics):
    return metrics["collisions"] + metrics["jointLimits"]


def improves(new, old):
    if new["successes"] != old["successes"]:
        return new["successes"] > old["successes"]
    # At equal success, swapping collision failures for joint-limit failures
    # is only useful when the controller also gets closer to the goal.
    error_reduction = old["medianDistance"] - new["medianDistance"]
    failure_reduction = constraint_failures(old) - constraint_failures(new)
    return ((failure_reduction >= 0 and error_reduction >= 0.02)
            or (failure_reduction > 0 and error_reduction >= -0.02))


def merit(metrics):
    return (metrics["successes"], -metrics["medianDistance"],
            -constraint_failures(metrics), -metrics["collisions"])


class Supervisor:
    def __init__(self, config_path):
        self.config = read_json(config_path)
        self.root = config_path.parent
        self.project = Path(self.config["projectRoot"])
        self.original = Path(self.config["originalRun"])
        self.jobs = self.root / "jobs"
        self.jobs.mkdir(exist_ok=True)
        self.expires = datetime.fromisoformat(self.config["expiresUtc"])
        self.commands = matlab_commands()

    def note(self, message):
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        with (self.root / "supervisor.log").open("a", encoding="utf-8") as handle:
            handle.write(f"{timestamp}  {message}\n")
        print(message)

    def is_active(self, path):
        return any(str(path).casefold() in command for command in self.commands)

    def records(self):
        for source in sorted(self.jobs.glob("*/job.json")):
            request = read_json(source)
            output = source.with_name("result.json")
            result = read_json(output) if output.is_file() else None
            yield request, source.parent, result, self.is_active(source)

    def launch(self, mode, paths, **overrides):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        directory = self.jobs / f"{stamp}-{mode}"
        directory.mkdir()
        request = {
            "mode": mode,
            "projectRoot": str(self.project),
            "originalRun": str(self.original),
            "checkpointPaths": [str(path) for path in paths],
            "validationBank": str(self.root / "validation-bank.mat"),
            "validationCases": self.config["validationCases"],
            "validationSeed": self.config["validationSeed"],
            **overrides,
        }
        path = directory / "job.json"
        write_json(path, request)
        matlab_path = str(Path(__file__).resolve().parent).replace("'", "''")
        request_path = str(path).replace("'", "''")
        expression = f"addpath('{matlab_path}'); td3_supervisor_job('{request_path}')"
        process = subprocess.Popen(
            [self.config["matlab"], "-wait", "-logfile", str(directory / "matlab.log"), "-batch", expression],
            cwd=self.project, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, creationflags=NO_WINDOW,
        )
        self.note(f"Started {mode} job for {paths[0].name}, MATLAB launcher PID {process.pid}. {directory}")

    def baseline(self, records):
        continuations = sorted(self.original.glob("Resume_*"))
        recoveries = [directory for request, directory, _, _ in records if request["mode"] == "recover"]
        segments = [self.original, *continuations, *recoveries]
        logs = [Path(self.config["originalLog"])]
        logs.extend(segment / "training.log" for segment in continuations)
        logs.extend(directory / "matlab.log" for directory in recoveries)
        active = any(self.is_active(log) for log in logs)
        episode, steps = max(map(last_episode, logs), key=lambda progress: progress[1])
        checkpoints = [path for segment in segments for path in (segment / "checkpoints").glob("Agent*.mat")
                       if CHECKPOINT.fullmatch(path.name) and time.time() - path.stat().st_mtime > 20]
        checkpoints.sort(key=lambda path: (checkpoint_episode(path), path.stat().st_mtime_ns), reverse=True)
        finals = [segment / "final.mat" for segment in reversed(segments) if (segment / "final.mat").is_file()]
        return active, episode, steps, checkpoints, finals

    def run(self):
        if datetime.now(timezone.utc) >= self.expires:
            self.note("The monitoring window has ended.")
            return
        records = list(self.records())
        active, episode, steps, checkpoints, finals = self.baseline(records)
        evaluations = {}
        for request, _, result, _ in records:
            if request["mode"] == "validate" and result:
                evaluations[result["episode"]] = result
        validations = sorted(evaluations.values(), key=lambda result: result["totalSteps"])
        trials = [record for record in records if record[0]["mode"] == "trial"]
        completed_trials = [{"preset": request["preset"], "finalAgent": str(directory / "final.mat"), **result}
                            for request, directory, result, _ in trials if result]
        candidates = [{"agentFile": result["checkpoint"], "validation": result["validation"]}
                      for result in validations]
        candidates.extend({"agentFile": trial["finalAgent"], "validation": trial["after"]}
                          for trial in completed_trials if improves(trial["after"], trial["before"]))
        unfinished = [{"mode": request["mode"], "log": str(directory / "matlab.log")}
                      for request, directory, result, running in records if not result and not running]
        summary = {"checkedUtc": datetime.now(timezone.utc).isoformat(), "trainingActive": active,
                   "episode": episode, "interactions": steps,
                   "latestCheckpoint": str(checkpoints[0]) if checkpoints else None,
                   "finalAgent": str(finals[0]) if finals else None, "trialsStarted": len(trials),
                   "latestValidation": validations[-1] if validations else None,
                   "bestValidatedAgent": max(candidates, key=lambda item: merit(item["validation"]), default=None),
                   "completedTrials": completed_trials, "unfinishedJobs": unfinished}
        write_json(self.root / "status.json", summary)
        self.note(f"Baseline {'active' if active else 'inactive'} at episode {episode}, {steps} interactions.")
        if validations:
            latest = validations[-1]
            self.note(f"Latest validation, episode {latest['episode']}: {json.dumps(latest['validation'])}.")
        if unfinished:
            self.note(f"Latest job that stopped before publishing results: {unfinished[-1]['log']}.")
        for trial in summary["completedTrials"]:
            decision = "improved" if improves(trial["after"], trial["before"]) else "did not improve"
            self.note(f"Trial {trial['preset']} {decision} versus its starting checkpoint: {json.dumps(trial['after'])}.")

        if not active and not finals:
            self.recover(checkpoints, records)
            return
        if any(running and request["mode"] != "recover" for request, _, _, running in records):
            self.note("A validation or experiment is already running.")
            return
        if finals and not active and not any(record[2] for record in records if record[0]["mode"] == "heldout"):
            if not (finals[0].parent / "evaluation.mat").is_file():
                heldout_attempts = sum(record[0]["mode"] == "heldout" for record in records)
                if heldout_attempts < 2:
                    self.launch("heldout", finals[:1])
                    return
                self.note("Final held-out evaluation is incomplete after two attempts. Review its job logs.")

        if self.start_experiment(validations, trials):
            return
        attempted = {request["checkpointPaths"][0] for request, _, _, _ in records if request["mode"] == "validate"}
        pending = [path for path in checkpoints if str(path) not in attempted and checkpoint_episode(path) not in evaluations]
        if pending and (not validations or checkpoint_episode(pending[0]) > validations[-1]["episode"]):
            self.launch("validate", pending[:3])
        else:
            self.note("No newer unevaluated checkpoint is available.")

    def recover(self, checkpoints, records):
        if not checkpoints:
            self.note("Training is inactive and no finished checkpoint was found.")
            return
        source = checkpoints[0]
        attempts = [(request, directory) for request, directory, _, _ in records
                    if request["mode"] == "recover"]
        if attempts:
            previous, directory = attempts[-1]
            if previous["checkpointPaths"][0] == str(source) and last_episode(directory / "matlab.log")[0] <= checkpoint_episode(source):
                self.note(f"Recovery from {source.name} already failed to advance. Review {directory / 'matlab.log'}.")
                return
        self.launch("recover", checkpoints[:5], trainingSeed=2300 + len(attempts))

    def start_experiment(self, validations, trials):
        fresh_evidence = not trials or len(validations) > trials[-1][0]["validationCount"]
        if len(validations) < 3 or len(trials) >= self.config["maxTrials"] or not fresh_evidence:
            return False
        if (self.expires - datetime.now(timezone.utc)).total_seconds() < 3600:
            return False
        earlier, previous, latest = [result["validation"] for result in validations[-3:]]
        if improves(previous, earlier) or improves(latest, previous):
            return False

        used = {request["preset"] for request, _, _, _ in trials}
        choices = [preset for preset in PRESETS if preset not in used]
        if not choices:
            return False
        anchor = max(validations, key=lambda result: merit(result["validation"]))
        preset = self.choose_preset(choices, validations[-3:])
        self.note(f"No meaningful improvement across three checkpoints. Trial from episode {anchor['episode']}: {preset}.")
        self.launch("trial", [Path(anchor["checkpoint"])], preset=preset, validationCount=len(validations),
                    trainingSeed=2400 + len(trials), trialBudget=self.config["trialBudget"])
        return True

    def choose_preset(self, choices, evidence):
        latest = evidence[-1]["validation"]
        preferred = "higher-discount" if latest["timeouts"] > latest["collisions"] + latest["jointLimits"] else "lower-exploration"
        fallback = preferred if preferred in choices else choices[0]
        if len(choices) == 1 or not self.config.get("codex"):
            return fallback
        schema = self.root / "decision-schema.json"
        output = self.root / "decision.json"
        write_json(schema, {"type": "object", "properties": {"preset": {"type": "string", "enum": choices},
                   "reason": {"type": "string"}}, "required": ["preset", "reason"], "additionalProperties": False})
        prompt = ("Choose one bounded TD3 simulation experiment using only these validation metrics. "
                  "lower-exploration changes action noise standard deviation to 0.18. "
                  "higher-discount changes discount factor to 0.995. "
                  "Choose only an allowed preset. Do not execute commands or edit anything. "
                  f"Metrics: {json.dumps([result['validation'] for result in evidence])}")
        try:
            subprocess.run([self.config["codex"], "exec", "--sandbox", "read-only", "--ephemeral", "-C",
                            str(self.project), "--output-schema", str(schema), "-o", str(output), prompt],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           check=True, timeout=120, creationflags=NO_WINDOW)
            decision = read_json(output)
            if decision["preset"] in choices:
                self.note(f"Codex trial rationale: {decision['reason']}")
                return decision["preset"]
        except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
            self.note(f"Codex selection unavailable ({error.__class__.__name__}). Using the validation-based preset.")
        return fallback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config_path = parser.parse_args().config.resolve(strict=True)
    with monitor_lock(config_path.parent) as acquired:
        if not acquired:
            return
        try:
            Supervisor(config_path).run()
        except Exception as error:
            with (config_path.parent / "supervisor.log").open("a", encoding="utf-8") as handle:
                handle.write(f"{datetime.now().astimezone().isoformat()}  Check failed: {error}\n")
            raise


if __name__ == "__main__":
    main()
