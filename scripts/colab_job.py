"""Run a GPU job on Google Colab from this computer, with the Colab CLI (`colab`).

A job is one Colab session that this script makes. The script:
1. makes the session (`colab new`) with an L4 GPU (`--gpu` for another, `--cpu` for none), and writes its name in a registry;
2. mounts Google Drive at /content/drive (`colab drivemount`);
3. clones this repository at a branch or commit (and aula, for the test set), and installs it with uv;
4. starts your command detached (setsid + nohup on the VM), so it continues when the CLI disconnects;
5. keeps the kernel busy until the command ends ("hold"), so Colab sees an active session.

The data and the checkpoints live on Drive under one root (`AULA_ROOT`, default
/content/drive/MyDrive/aula-voice). The job's log is on the VM disk and is copied to
`$AULA_ROOT/jobs/<job>/` each minute and at the end.

    uv run python scripts/colab_job.py start data-1 --ref main --cmd \\
        'uv run python -m aula_voice.data build --texts ... --aula /content/aula --out $AULA_ROOT/data/full ...'
    uv run python scripts/colab_job.py status data-1
    uv run python scripts/colab_job.py fetch data-1 --path /content/drive/MyDrive/aula-voice/data/full/manifest.json
    uv run python scripts/colab_job.py stop data-1

Several jobs can run at once, each in its own session. A job writes its checkpoints in its own
folder, `$RUN_DIR` ($AULA_ROOT/runs/<job>). Jobs can read the same data folder, but only one job may
make it (`ensure`): the other jobs call `scripts/wait_data.py` first.

Resume: each command must continue from its files on Drive (the data pipeline makes only missing
shards; training resumes from its last checkpoint). `status` sees when Colab stopped a session, and
writes it to the ledger. `start <job>` again makes a new session for the same job (`av-<job>-2`, ...)
with the same folders, so the job continues.

Safety:
- The default GPU is the L4. Another GPU needs the owner's go (`--owner-go`). The script makes no
  session when the balance is below the floor (`--floor`, default 100 units), and prints the
  balance before and after each job.
- The script uses its own Colab CLI state file (`runs/colab/cli-sessions.json`), so `colab` never
  sees the names of sessions that other people or programs made. Each command also refuses a job
  that is not in the registry (`runs/colab/jobs.json`). It never stops a session it did not make.
- Each job writes the compute units to the ledger `runs/colab/ledger.jsonl`: the balance before
  `new` and after `stop`, the hours, and the rate of the session (the account rate with the
  session minus the rate before it). Other sessions of the account also spend units in that time,
  so `units_estimate` (rate x hours) is the better number for one job; `balance_delta` is the
  upper bound.

CUDA: the lock has torch and onnxruntime-gpu for CUDA 13, which need an NVIDIA driver of 580 or
newer. Colab's L4 VM has one, so the CUDA 12 path is only a fallback. With `--cuda auto` (the
default) setup reads the driver version. If it is older than 580, it installs CUDA 12 builds of
torch and onnxruntime-gpu over the lock (`--cuda 12` forces this; see CUDA12_TORCH_INDEX and
CUDA12_ORT below). A session without a GPU gets the `cpu` group.
Jobs then run with UV_NO_SYNC=1, so `uv run` keeps these packages.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = REPO_ROOT / "runs" / "colab"
REPO_URL = "https://github.com/lucasavila00/aula-voice.git"
AULA_URL = "https://github.com/lucasavila00/aula.git"
DRIVE = "/content/drive"
DEFAULT_ROOT = "/content/drive/MyDrive/aula-voice"
VM_REPO = "/content/aula-voice"
VM_AULA = "/content/aula"
VM_JOBS = "/content/jobs"
SESSION_PREFIX = "av-"
GPUS = ("L4", "A100", "H100", "T4", "G4")
# The owner's pick: about 2.3 units an hour, bf16, and a driver for CUDA 13 (torch 2.14+cu130 on the VM).
DEFAULT_GPU = "L4"
# The owner's rule: start no session when the balance is below this. Other GPUs need the owner's go.
BALANCE_FLOOR = 100.0
# The owner allows 50 GB on Drive for this project: warn above 40 GB, start no job above 50 GB.
DRIVE_WARN_GB = 40.0
DRIVE_LIMIT_GB = 50.0
JOB_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")
# The CUDA 12 builds, for a driver older than 580. Change them here if the lock moves.
CUDA13_MIN_DRIVER = 580
CUDA12_TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
CUDA12_ORT = "onnxruntime-gpu[cuda,cudnn]>=1.22,<1.24"


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def hours_between(start: str, end: str) -> float:
    return (dt.datetime.fromisoformat(end) - dt.datetime.fromisoformat(start)).total_seconds() / 3600


# ---------------------------------------------------------------- the Colab CLI


@dataclass
class Usage:
    balance: float
    rate: float
    assignments: int


def parse_usage(text: str) -> Usage:
    """The output of `colab usage`."""
    balance = re.search(r"Current balance:\s*([-\d.]+)", text)
    rate = re.search(r"Usage rate:\s*([-\d.]+)", text)
    count = re.search(r"Active assignments:\s*(\d+)", text)
    if not (balance and rate and count):
        raise ValueError(f"cannot read `colab usage`: {text!r}")
    return Usage(float(balance.group(1)), float(rate.group(1)), int(count.group(1)))


def drive_auth_url(text: str) -> str | None:
    """The consent URL that `colab drivemount` prints when Drive access is not granted yet."""
    found = re.search(r"Please visit:\s*(\S+)", text)
    return found.group(1) if found else None


@dataclass
class Result:
    code: int
    out: str
    err: str = ""


class Colab:
    """Calls `colab --config <our state file> ...`. `runner` is replaced in the tests."""

    def __init__(self, state_dir: Path = STATE_DIR, runner=None, binary: str = "colab"):
        self.config = state_dir / "cli-sessions.json"
        self.binary = binary
        self.runner = runner or self._run
        self.calls: list[list[str]] = []

    @staticmethod
    def _run(argv: list[str], stdin: str | None, timeout: float | None, stream: bool) -> Result:
        # A new session (setsid) has no controlling terminal: `colab drivemount` then cannot wait on
        # /dev/tty for a person, and reads our empty stdin instead.
        kwargs = dict(text=True, start_new_session=True)
        if stdin is None:
            kwargs["stdin"] = subprocess.DEVNULL
        else:
            kwargs["input"] = stdin
        try:
            if stream:
                done = subprocess.run(argv, timeout=timeout, **kwargs)
                return Result(done.returncode, "")
            done = subprocess.run(argv, capture_output=True, timeout=timeout, **kwargs)
            return Result(done.returncode, done.stdout, done.stderr)
        except subprocess.TimeoutExpired as error:
            out = error.stdout.decode() if isinstance(error.stdout, bytes) else (error.stdout or "")
            return Result(124, out, "timeout")

    def __call__(self, *args: str, stdin: str | None = None, timeout: float | None = 600, stream=False) -> Result:
        argv = [self.binary, "--config", str(self.config), *args]
        self.calls.append(argv)
        return self.runner(argv, stdin, timeout, stream)

    def usage(self) -> Usage:
        result = self("usage", timeout=60)
        if result.code:
            raise RuntimeError(f"`colab usage` failed: {result.err or result.out}")
        return parse_usage(result.out)

    def ssh(self, session: str, script: str, timeout: float | None = 600, stream=False) -> Result:
        """Run a bash script on the VM (piped to `colab ssh -s S -- bash`)."""
        return self("ssh", "-s", session, "--", "bash", stdin=script, timeout=timeout, stream=stream)


# ---------------------------------------------------------------- the registry and the ledger


@dataclass
class Job:
    name: str
    session: str
    gpu: str | None
    ref: str
    high_mem: bool = False
    cuda: str = "auto"
    root: str = DEFAULT_ROOT
    created_at: str = ""
    stopped_at: str | None = None
    balance_before: float | None = None
    rate_before: float | None = None
    session_rate: float | None = None
    commit: str | None = None
    commands: list = field(default_factory=list)
    # The earlier sessions of this job (a job that is started again after a stop resumes).
    sessions: list = field(default_factory=list)


class Registry:
    """runs/colab/jobs.json: the jobs (and so the sessions) that this script made."""

    def __init__(self, state_dir: Path = STATE_DIR):
        self.dir = state_dir
        self.path = state_dir / "jobs.json"
        self.ledger = state_dir / "ledger.jsonl"

    def load(self) -> dict[str, Job]:
        if not self.path.exists():
            return {}
        return {k: Job(**v) for k, v in json.loads(self.path.read_text()).items()}

    def save(self, jobs: dict[str, Job]):
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: v.__dict__ for k, v in jobs.items()}, indent=1) + "\n")
        tmp.replace(self.path)

    def get(self, name: str) -> Job:
        job = self.load().get(name)
        if job is None:
            raise SystemExit(f"no job {name!r} in {self.path}: this script did not make it, so it will not touch it")
        return job

    def put(self, job: Job):
        jobs = self.load()
        jobs[job.name] = job
        self.save(jobs)

    def drive_gb(self) -> float | None:
        path = self.dir / "drive.json"
        return json.loads(path.read_text())["gb"] if path.exists() else None

    def set_drive_gb(self, gb: float):
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "drive.json").write_text(json.dumps({"gb": round(gb, 3), "time": now()}) + "\n")

    def record(self, event: str, job: Job, **values):
        self.dir.mkdir(parents=True, exist_ok=True)
        row = {
            "time": now(),
            "event": event,
            "job": job.name,
            "session": job.session,
            "gpu": job.gpu or "CPU",
            **values,
        }
        with self.ledger.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        return row


def stop_row(job: Job, after: Usage | None, stopped_at: str) -> dict:
    """The ledger values of a stopped job."""
    hours = hours_between(job.created_at, stopped_at) if job.created_at else None
    row = {
        "ref": job.ref,
        "commit": job.commit,
        "hours": round(hours, 4) if hours is not None else None,
        "balance_before": job.balance_before,
        "session_rate": job.session_rate,
    }
    if after is not None:
        row["balance_after"] = after.balance
        if job.balance_before is not None:
            row["balance_delta"] = round(job.balance_before - after.balance, 4)
    if hours is not None and job.session_rate is not None:
        row["units_estimate"] = round(hours * job.session_rate, 4)
    return row


# ---------------------------------------------------------------- the scripts that run on the VM


def uses_drive(job: Job) -> bool:
    """A root outside /content/drive (for a test) needs no Drive: no mount, no check."""
    return job.root.startswith(DRIVE + "/")


def setup_script(job: Job, aula_ref: str | None) -> str:
    """Clone the repository (and aula) and install the environment. Safe to run again."""
    q = shlex.quote
    lines = [
        "set -euo pipefail",
        f"REPO={VM_REPO} REF={q(job.ref)} CUDA_MODE={q(job.cuda)}",
        *(
            [f"test -d {DRIVE}/MyDrive || {{ echo 'Google Drive is not mounted' >&2; exit 3; }}"]
            if uses_drive(job)
            else []
        ),
        f"mkdir -p {q(job.root)}/jobs {VM_JOBS}",
        "command -v uv >/dev/null || python3 -m pip install -q uv",
        # The VM's Python can be newer than pyproject allows (3.11-3.12): uv installs its own.
        "export UV_PYTHON_DOWNLOADS=automatic",
        "uv python install -q 3.12",
        f'[ -d "$REPO/.git" ] || git clone -q {REPO_URL} "$REPO"',
        'git -C "$REPO" fetch -q origin "$REF"',
        'git -C "$REPO" checkout -q --detach FETCH_HEAD',
        'echo "commit $(git -C "$REPO" rev-parse HEAD)"',
    ]
    if aula_ref:
        lines += [
            f"[ -d {VM_AULA}/.git ] || git clone -q --filter=blob:none {AULA_URL} {VM_AULA}",
            f"git -C {VM_AULA} fetch -q origin {q(aula_ref)} && git -C {VM_AULA} checkout -q --detach FETCH_HEAD",
            f'echo "aula $(git -C {VM_AULA} rev-parse HEAD)"',
        ]
    lines += [
        'cd "$REPO"',
        'DRIVER=""',
        "if command -v nvidia-smi >/dev/null; then",
        "  DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1)",
        "fi",
        'echo "driver ${DRIVER:-none}"',
        'if [ -z "$DRIVER" ]; then',
        "  BUILD=cpu",
        'elif [ "$CUDA_MODE" = auto ]; then',
        f'  if [ "${{DRIVER%%.*}}" -ge {CUDA13_MIN_DRIVER} ]; then BUILD=13; else BUILD=12; fi',
        "else",
        '  BUILD="$CUDA_MODE"',
        "fi",
        'echo "build $BUILD"',
        'if [ "$BUILD" = cpu ]; then',
        "  uv sync -q --frozen --python 3.12 --no-default-groups --group cpu --group dev",
        "else",
        "  uv sync -q --frozen --python 3.12 --no-default-groups --group gpu --group dev",
        "fi",
        'if [ "$BUILD" = 12 ]; then',
        "  TORCH=$(uv run --no-sync python -c 'import torch; print(torch.__version__.split(\"+\")[0])')",
        f'  uv pip install -q --reinstall-package torch "torch==$TORCH" --index-url {CUDA12_TORCH_INDEX} '
        "--extra-index-url https://pypi.org/simple",
        f"  uv pip install -q --reinstall-package onnxruntime-gpu {q(CUDA12_ORT)}",
        "fi",
        "uv run --no-sync python -c 'import torch, onnxruntime as o; "
        'print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "ort", o.__version__, o.get_available_providers())\'',
    ]
    return "\n".join(lines) + "\n"


def detached_script(directory: str, step: str, script: str) -> str:
    """Start `script` detached; it writes <step>.log, then <step>.code (its exit code)."""
    body = base64.b64encode(script.encode()).decode()
    return f"""set -euo pipefail
mkdir -p {directory}
cd {directory}
rm -f {step}.code {step}.log
echo {body} | base64 -d >{step}.sh
setsid nohup bash -c 'bash {step}.sh >{step}.log 2>&1; echo $? >{step}.code' </dev/null >/dev/null 2>&1 &
echo started
"""


def job_script(job: Job, command: str, index: int) -> str:
    """The detached script: runs the command, writes the exit code, copies the log to Drive."""
    local = f"{VM_JOBS}/{job.name}"
    remote = f"{job.root}/jobs/{job.name}"
    q = shlex.quote
    return f"""#!/bin/bash
export AULA_ROOT={q(job.root)} JOB={q(job.name)} JOB_DIR={q(local)} JOB_DRIVE={q(remote)}
export RUN_DIR={q(job.root)}/runs/{q(job.name)}
export UV_NO_SYNC=1 HF_HOME={q(job.root)}/cache/huggingface PYTHONUNBUFFERED=1
LOG={q(local)}/log.txt
mkdir -p "$JOB_DRIVE"
sync_log() {{ cp "$LOG" "$JOB_DRIVE/log.txt" 2>/dev/null; cp "$JOB_DIR"/exit_code "$JOB_DRIVE/" 2>/dev/null; true; }}
( while sleep 60; do sync_log; done ) &
SYNC=$!
echo "== command {index} started $(date -u +%FT%TZ) on $(hostname)" >>"$LOG"
cd {VM_REPO}
bash -c {q(command)} >>"$LOG" 2>&1
CODE=$?
echo "== command {index} ended $(date -u +%FT%TZ) with exit code $CODE" >>"$LOG"
echo "$CODE" >"$JOB_DIR/exit_code"
kill "$SYNC" 2>/dev/null
sync_log
"""


def launch_script(job: Job, command: str, index: int) -> str:
    local = f"{VM_JOBS}/{job.name}"
    body = base64.b64encode(job_script(job, command, index).encode()).decode()
    return f"""set -euo pipefail
mkdir -p {local}
if [ -f {local}/pid ] && kill -0 "$(cat {local}/pid)" 2>/dev/null; then
  echo "a command of this job is still running (pid $(cat {local}/pid))" >&2; exit 4
fi
rm -f {local}/exit_code
echo {body} | base64 -d >{local}/job-{index}.sh
setsid nohup bash {local}/job-{index}.sh </dev/null >/dev/null 2>&1 &
echo $! >{local}/pid
echo "started pid $(cat {local}/pid)"
"""


def hold_code(job: Job) -> str:
    """Python for the kernel: wait while the job runs, so the kernel is busy and Colab keeps the VM."""
    return f"""import os, time
pid = int(open("{VM_JOBS}/{job.name}/pid").read())
print("holding the kernel while pid", pid, "runs", flush=True)
while True:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        break
    time.sleep(30)
print("the job ended", flush=True)
"""


def status_script(job: Job, lines: int) -> str:
    local = f"{VM_JOBS}/{job.name}"
    return f"""cd {local} 2>/dev/null || {{ echo "no job folder"; exit 0; }}
if [ -f pid ] && kill -0 "$(cat pid)" 2>/dev/null; then echo "state: running (pid $(cat pid))";
elif [ -f exit_code ]; then echo "state: ended, exit code $(cat exit_code)";
else echo "state: not started"; fi
echo "--- log (last {lines} lines)"
tail -n {lines} log.txt 2>/dev/null
echo "--- GPU"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,driver_version --format=csv,noheader 2>/dev/null \
  || echo "no GPU"
echo "--- size of the root: $(du -sb {shlex.quote(job.root)} 2>/dev/null | cut -f1) bytes"
echo "--- disk and load"
df -h /content | tail -n1
uptime
"""


# ---------------------------------------------------------------- the commands


class Harness:
    def __init__(self, colab: Colab | None = None, registry: Registry | None = None, out=print, sleep=time.sleep):
        self.sleep = sleep
        self.poll_seconds = 15.0
        self.colab = colab or Colab()
        self.registry = registry or Registry()
        self.out = out

    # Each step is its own command too, to continue after a failure.

    def new(
        self,
        name: str,
        gpu: str | None,
        ref: str,
        high_mem=False,
        cuda="auto",
        root=DEFAULT_ROOT,
        floor=BALANCE_FLOOR,
        owner_go=False,
    ) -> Job:
        if not JOB_NAME.match(name):
            raise SystemExit(f"job name must match {JOB_NAME.pattern}")
        old = self.registry.load().get(name)
        if old is not None and not old.stopped_at:
            if self.alive(old):
                raise SystemExit(f"job {name!r} runs in {old.session}: use status or launch, or stop it first")
            self.lost(old)
        if gpu is not None and gpu not in GPUS:
            raise SystemExit(f"--gpu must be one of {GPUS} (or None for a CPU session)")
        if gpu not in (None, DEFAULT_GPU) and not owner_go:
            raise SystemExit(f"{gpu} needs the owner's go (then pass --owner-go); {DEFAULT_GPU} and CPU do not")
        known = self.registry.drive_gb()
        if known is not None and known > DRIVE_LIMIT_GB:
            raise SystemExit(
                f"the project's Drive folder had {known:.1f} GB at the last check (limit {DRIVE_LIMIT_GB:.0f} GB): "
                "no session is made. Free space on Drive first (then `status` or `start` records the new size)."
            )
        before = self.colab.usage()
        self.out(f"balance before: {before.balance} units (account rate {before.rate}/h)")
        if before.balance < floor:
            raise SystemExit(f"the balance {before.balance} is below the floor {floor}: no session is made. Report it.")
        earlier = []
        if old is not None:
            # Start the job again: the same Drive folders, so the command continues from its files.
            earlier = old.sessions + [
                {
                    "session": old.session,
                    "created_at": old.created_at,
                    "stopped_at": old.stopped_at,
                    "commit": old.commit,
                    "commands": old.commands,
                }
            ]
            self.out(f"job {name} starts again (session {len(earlier) + 1}); its folders on Drive are kept")
        job = Job(
            name,
            SESSION_PREFIX + name + (f"-{len(earlier) + 1}" if earlier else ""),
            gpu,
            ref,
            high_mem,
            cuda,
            root,
            created_at=now(),
            balance_before=before.balance,
            rate_before=before.rate,
            sessions=earlier,
        )
        args = ["new", "-s", job.session] + (["--gpu", gpu] if gpu else []) + (["--high-mem"] if high_mem else [])
        # Write the job first: if `new` half-works, `stop` can still release the session.
        self.registry.put(job)
        result = self.colab(*args, timeout=900)
        if result.code:
            self.out(result.out + result.err)
            raise SystemExit(f"`colab new` failed (exit {result.code}); run `stop {name}` to clean up")
        after = self.colab.usage()
        job.session_rate = round(after.rate - before.rate, 4)
        job.created_at = now()
        self.registry.put(job)
        self.registry.record(
            "new",
            job,
            ref=ref,
            balance=before.balance,
            rate_before=before.rate,
            rate_after=after.rate,
            session_rate=job.session_rate,
        )
        self.out(f"session {job.session}: {gpu or 'CPU'}, {job.session_rate} units/h")
        return job

    def alive(self, job: Job) -> bool:
        """Is the job's session on the server? (`colab sessions`; when it cannot tell: yes.)"""
        result = self.colab("sessions", timeout=120)
        if result.code:
            return True
        return f"[{job.session}]" in result.out

    def lost(self, job: Job):
        """The session is gone (Colab stopped it): write it to the ledger as a stop."""
        stopped = now()
        try:
            after = self.colab.usage()
        except RuntimeError:
            after = None
        job.stopped_at = stopped
        self.registry.put(job)
        self.registry.record("lost", job, **stop_row(job, after, stopped))
        self.out(f"the session {job.session} is gone. `start {job.name} ...` makes a new session that resumes the job")

    def mount(self, name: str, consent_wait: float = 180) -> bool:
        """Mount Drive. Colab's Drive grant is per VM: on a new session the CLI opens a consent tab in
        the default browser. The CLI does not wait for the click here (it has no terminal), so the
        first try fails. We wait for the click (`consent_wait` seconds, or until the file
        runs/colab/drive-granted is touched), then try once more: that try needs no click."""
        job = self.registry.get(name)
        for attempt in (1, 2):
            started = time.time()
            result = self.colab("drivemount", "-s", job.session, DRIVE, timeout=300)
            check = self.colab.ssh(job.session, f"test -d {DRIVE}/MyDrive && echo mounted\n", timeout=120)
            if "mounted" in check.out:
                self.out("Google Drive is mounted")
                return True
            url = drive_auth_url(result.out)
            if not url or attempt == 2:
                self.out(result.out[-2000:] + result.err[-2000:])
                break
            signal = self.registry.dir / "drive-granted"
            self.out(
                f"Drive needs one click for this session: a consent tab opened in the default browser "
                f"(or open the URL below). Click Allow. Waiting {consent_wait:.0f} s, or until "
                f"`touch {signal}`.\n{url}"
            )
            waited = 0.0
            while waited < consent_wait:
                if signal.exists() and signal.stat().st_mtime > started:
                    break
                self.sleep(5)
                waited += 5
        self.out(f"Google Drive is not mounted. After the click, run: scripts/colab_job.py mount {name}")
        return False

    def detached(self, job: Job, step: str, script: str, limit: float = 3600) -> str:
        """Run a script on the VM detached, and poll it with short `colab ssh` calls (a long call can
        lose its connection). Returns the script's log; stops with its exit code if it failed."""
        launched = self.colab.ssh(job.session, detached_script(f"{VM_JOBS}/{job.name}", step, script), timeout=120)
        if launched.code:
            self.out(launched.out + launched.err)
            raise SystemExit(f"{step}: cannot start it (exit {launched.code})")
        base = f"{VM_JOBS}/{job.name}/{step}"
        waited = 0.0
        while True:
            polled = self.colab.ssh(
                job.session, f"cat {base}.code 2>/dev/null; echo ---; tail -n 2 {base}.log\n", timeout=120
            )
            code, _, tail = polled.out.partition("---")
            if code.strip():
                break
            if waited > limit:
                raise SystemExit(f"{step}: not done after {limit:.0f} s; it still runs on the VM ({base}.log)")
            self.out(f"{step}: {tail.strip()[-200:]}")
            self.sleep(self.poll_seconds)
            waited += self.poll_seconds
        log = self.colab.ssh(job.session, f"cat {base}.log\n", timeout=120).out
        self.out(log)
        if code.strip() != "0":
            raise SystemExit(f"{step} failed (exit {code.strip()})")
        return log

    def setup(self, name: str, aula_ref: str | None = "main") -> str | None:
        job = self.registry.get(name)
        log = self.detached(job, "setup", setup_script(job, aula_ref))
        found = re.search(r"^commit ([0-9a-f]{40})$", log, re.M)
        job.commit = found.group(1) if found else None
        self.registry.put(job)
        self.registry.record("setup", job, ref=job.ref, commit=job.commit)
        return job.commit

    def drive_check(self, job: Job) -> float | None:
        """The size of the Drive root in GB (du on the VM); warn above 40 GB, stop above 50 GB."""
        if not uses_drive(job):
            return None
        result = self.colab.ssh(job.session, f"du -sb {shlex.quote(job.root)} 2>/dev/null | cut -f1\n", timeout=600)
        try:
            size = int(result.out.strip().splitlines()[-1]) / 1e9
        except (ValueError, IndexError):
            return None
        self.registry.set_drive_gb(size)
        self.out(f"Drive root {job.root}: {size:.2f} GB")
        if size > DRIVE_LIMIT_GB:
            raise SystemExit(
                f"the Drive root has {size:.1f} GB, above the limit of {DRIVE_LIMIT_GB:.0f} GB: no job starts"
            )
        if size > DRIVE_WARN_GB:
            self.out(
                f"WARNING: the Drive root has {size:.1f} GB, above {DRIVE_WARN_GB:.0f} GB (limit {DRIVE_LIMIT_GB:.0f})"
            )
        return size

    def launch(self, name: str, command: str, hold=True):
        job = self.registry.get(name)
        self.drive_check(job)
        index = len(job.commands) + 1
        result = self.colab.ssh(job.session, launch_script(job, command, index), timeout=120)
        self.out(result.out + result.err)
        if result.code:
            raise SystemExit(f"launch failed (exit {result.code})")
        job.commands.append({"index": index, "command": command, "started_at": now()})
        self.registry.put(job)
        self.registry.record("launch", job, index=index, command=command, commit=job.commit)
        if hold:
            self.hold(name)

    def hold(self, name: str):
        """Start the hold cell and let the CLI go after a few seconds: the kernel keeps running it."""
        job = self.registry.get(name)
        result = self.colab("exec", "-s", job.session, "--timeout", "20", stdin=hold_code(job), timeout=90)
        # The CLI gives up after 20 s without output (TimeoutError): expected, the cell keeps running.
        self.out(
            "hold cell sent" if "holding the kernel" in result.out or "Timeout" in result.err else result.err[-300:]
        )
        self.out("the kernel holds the session while the job runs (status and fetch use ssh and the files API)")

    def start(
        self,
        name,
        gpu,
        ref,
        command,
        high_mem=False,
        cuda="auto",
        root=DEFAULT_ROOT,
        aula_ref="main",
        hold=True,
        floor=BALANCE_FLOOR,
        owner_go=False,
    ):
        self.new(name, gpu, ref, high_mem, cuda, root, floor, owner_go)
        if uses_drive(self.registry.get(name)) and not self.mount(name):
            raise SystemExit(
                f"stopped before setup: Drive is not mounted. The session {self.registry.get(name).session} "
                f"runs (and costs units) until `stop {name}`"
            )
        try:
            self.drive_check(self.registry.get(name))
        except SystemExit:
            self.stop(name)
            raise
        self.setup(name, aula_ref)
        if command:
            self.launch(name, command, hold)

    def status(self, name: str, lines=30):
        job = self.registry.get(name)
        self.out(f"job {name}: session {job.session}, {job.gpu or 'CPU'}, ref {job.ref}, commit {job.commit}")
        if job.stopped_at:
            self.out(f"stopped at {job.stopped_at}")
            return
        if not self.alive(job):
            self.lost(job)
            return
        result = self.colab.ssh(job.session, status_script(job, lines), timeout=600)
        self.out(result.out + result.err)
        size = re.search(r"size of the root: (\d+) bytes", result.out)
        if size and uses_drive(job):
            gb = int(size.group(1)) / 1e9
            self.registry.set_drive_gb(gb)
            self.out(f"Drive root: {gb:.2f} GB of {DRIVE_LIMIT_GB:.0f} GB")
            if gb > DRIVE_WARN_GB:
                self.out(f"WARNING: above {DRIVE_WARN_GB:.0f} GB; no new job starts above {DRIVE_LIMIT_GB:.0f} GB")
        usage = self.colab.usage()
        hours = hours_between(job.created_at, now())
        estimate = round(hours * (job.session_rate or 0), 3)
        self.out(
            f"units: balance {usage.balance}, account rate {usage.rate}/h, this session {job.session_rate}/h "
            f"for {hours:.2f} h = about {estimate}"
        )

    def fetch(self, name: str, paths: list[str], dest: Path | None = None) -> Path:
        """Download the job's log and exit code, and the files or folders in `paths` (as .tar.gz)."""
        job = self.registry.get(name)
        dest = dest or self.registry.dir / name
        dest.mkdir(parents=True, exist_ok=True)
        local = f"{VM_JOBS}/{job.name}"
        for remote in (f"{local}/log.txt", f"{local}/exit_code"):
            got = self.colab("download", "-s", job.session, remote, str(dest / Path(remote).name), timeout=600)
            if got.code:
                self.out(f"not downloaded: {remote}")
        for number, remote in enumerate(paths):
            target = f"{local}/fetch-{number}.tar.gz"
            q = shlex.quote
            packed = self.colab.ssh(
                job.session,
                f"tar -czf {q(target)} -C {q(str(Path(remote).parent))} {q(Path(remote).name)}\n",
                timeout=1800,
            )
            if packed.code:
                self.out(f"cannot pack {remote}: {packed.err or packed.out}")
                continue
            archive = dest / f"{Path(remote).name}.tar.gz"
            got = self.colab("download", "-s", job.session, target, str(archive), timeout=3600)
            if got.code:
                self.out(f"not downloaded: {remote}")
                continue
            subprocess.run(["tar", "-xzf", str(archive), "-C", str(dest)], check=True)
            archive.unlink()
        self.out(f"fetched to {dest}")
        return dest

    def stop(self, name: str) -> dict:
        job = self.registry.get(name)
        if job.stopped_at:
            raise SystemExit(f"job {name} was stopped at {job.stopped_at}")
        result = self.colab("stop", "-s", job.session, timeout=300)
        self.out(result.out + result.err)
        stopped = now()
        try:
            after = self.colab.usage()
        except RuntimeError as error:
            self.out(str(error))
            after = None
        job.stopped_at = stopped
        self.registry.put(job)
        row = self.registry.record("stop", job, stop_exit=result.code, **stop_row(job, after, stopped))
        self.out(json.dumps(row, indent=1))
        self.out("The balance can update some minutes later: run `ledger --refresh` to add a later reading.")
        return row

    def ledger(self, refresh=False):
        if refresh:
            usage = self.colab.usage()
            self.registry.dir.mkdir(parents=True, exist_ok=True)
            with self.registry.ledger.open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "time": now(),
                            "event": "balance",
                            "balance": usage.balance,
                            "rate": usage.rate,
                            "assignments": usage.assignments,
                        }
                    )
                    + "\n"
                )
        if not self.registry.ledger.exists():
            self.out("no ledger yet")
            return
        for line in self.registry.ledger.read_text().splitlines():
            row = json.loads(line)
            if row["event"] in ("stop", "balance"):
                self.out(line)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)

    def session_options(p):
        kind = p.add_mutually_exclusive_group()
        kind.add_argument("--gpu", choices=GPUS, default=DEFAULT_GPU, help=f"default {DEFAULT_GPU}")
        kind.add_argument("--cpu", action="store_true", help="a CPU session (no GPU)")
        p.add_argument("--ref", required=True, help="the branch or commit of this repository to clone")
        p.add_argument("--high-mem", action="store_true")
        p.add_argument("--cuda", choices=("auto", "12", "13"), default="auto")
        p.add_argument(
            "--root",
            default=DEFAULT_ROOT,
            help="the folder on Drive for data, checkpoints and logs (a folder outside /content/drive: no Drive, for tests)",
        )
        p.add_argument("--floor", type=float, default=BALANCE_FLOOR, help="refuse to start below this balance")
        p.add_argument("--owner-go", action="store_true", help="the owner gave the go for a GPU other than L4")

    p = sub.add_parser("start", help="new + mount + setup + launch + hold")
    p.add_argument("job")
    session_options(p)
    p.add_argument("--aula-ref", default="main", help="the aula branch or commit to clone ('' for none)")
    p.add_argument("--no-hold", action="store_true")
    p.add_argument("--cmd", dest="command", help="the shell command to run in the repository")
    p = sub.add_parser("new", help="make the session only")
    p.add_argument("job")
    session_options(p)
    p = sub.add_parser("mount", help="mount Google Drive (one click in the browser per new session)")
    p.add_argument("job")
    p.add_argument("--consent-wait", type=float, default=180, help="seconds to wait for the click")
    p = sub.add_parser("setup", help="clone and install (again)")
    p.add_argument("job")
    p.add_argument("--aula-ref", default="main")
    p = sub.add_parser("launch", help="start one more command in the job's session")
    p.add_argument("job")
    p.add_argument("--no-hold", action="store_true")
    p.add_argument("--cmd", dest="command", required=True, help="the shell command to run in the repository")
    sub.add_parser("hold", help="start the hold cell again").add_argument("job")
    p = sub.add_parser("status", help="state, the end of the log, GPU use, units")
    p.add_argument("job")
    p.add_argument("-n", "--lines", type=int, default=30)
    p = sub.add_parser("fetch", help="download the log and the given files or folders to runs/colab/<job>/")
    p.add_argument("job")
    p.add_argument("--path", action="append", default=[], help="a file or folder on the VM or on Drive")
    sub.add_parser("stop", help="stop the session and write the units to the ledger").add_argument("job")
    sub.add_parser("list", help="the jobs of the registry")
    p = sub.add_parser("ledger", help="print the stop rows of the ledger")
    p.add_argument("--refresh", action="store_true", help="add a balance reading now")
    args = parser.parse_args(argv)

    if getattr(args, "cpu", False):
        args.gpu = None
    h = Harness()
    a = args.action
    if a == "start":
        h.start(
            args.job,
            args.gpu,
            args.ref,
            args.command,
            args.high_mem,
            args.cuda,
            args.root,
            args.aula_ref or None,
            not args.no_hold,
            args.floor,
            args.owner_go,
        )
    elif a == "new":
        h.new(args.job, args.gpu, args.ref, args.high_mem, args.cuda, args.root, args.floor, args.owner_go)
    elif a == "mount":
        sys.exit(0 if h.mount(args.job, args.consent_wait) else 1)
    elif a == "setup":
        h.setup(args.job, args.aula_ref or None)
    elif a == "launch":
        h.launch(args.job, args.command, not args.no_hold)
    elif a == "hold":
        h.hold(args.job)
    elif a == "status":
        h.status(args.job, args.lines)
    elif a == "fetch":
        h.fetch(args.job, args.path)
    elif a == "stop":
        h.stop(args.job)
    elif a == "list":
        for job in h.registry.load().values():
            print(
                f"{job.name}\t{job.session}\t{job.gpu or 'CPU'}\t{job.ref}\t{job.created_at}\t"
                f"{'stopped ' + job.stopped_at if job.stopped_at else 'live'}"
            )
    elif a == "ledger":
        h.ledger(args.refresh)


if __name__ == "__main__":
    main()
