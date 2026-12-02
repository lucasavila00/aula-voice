"""Run jobs on Google Colab from this computer, with the Colab CLI (`colab`) and rclone.

A job is one Colab session that this script makes. A job runs one or more tasks (for example
run 0 and run 1 side by side on one L4). The script:
1. makes the session (`colab new`): an L4 by default (`--gpu` for another, `--cpu` for none);
2. installs rclone and our rclone config on the VM (the remote `aula-drive`, Google Drive);
3. clones this repository at a branch or commit (and aula, for the test set) and installs it with uv;
4. starts each task detached (setsid + nohup), so it continues when the CLI disconnects.

Storage: the work is on the VM's disk under AULA_ROOT (/content/av). Google Drive
(`aula-drive:aula-voice`) keeps the copy that lasts. A task first copies down its run folder
(runs/<task>) and the data sets of `--pull`, then runs its command. A data set comes down only as
one tar: `<set>.tar` and `<set>.tar.sha256` on Drive (made by `python -m aula_voice.data pack`, and
at the end of a complete `data build`). The job checks the SHA-256 and unpacks the tar into the set
folder. No tar or a wrong SHA-256 stops the job. Every `--every` seconds (default 300), at the end
and when it is stopped, it copies up its run folder, its log (logs/<task>) and the folders of
`--push`, with `<folder>.tar` and its SHA-256 when they exist. In each upload, the `done.json` and
`manifest.json` files go last, and only the ones that were there before the upload started: so Drive
never shows a half shard as done. (`--drive-mount` uses a Drive mount instead, with one click in the
browser per new session.)

    uv run python scripts/colab_job.py start runs --ref main --task data \\
        --push data/sets/full \\
        --cmd 'uv run python -m aula_voice.data build --texts ... --aula /content/aula --out $AULA_ROOT/data/sets/full ...'
    uv run python scripts/colab_job.py launch runs --task run1 --pull data/sets/full \\
        --cmd 'uv run python scripts/wait_data.py --out $AULA_ROOT/data/sets/full --hours 25 && \\
               uv run python -m aula_voice.train --data $AULA_ROOT/data/sets/full --out $RUN_DIR ...'
    uv run python scripts/colab_job.py status runs --post     # also a comment on issue #10
    uv run python scripts/colab_job.py stop runs

In a task: AULA_ROOT, JOB, TASK, RUN_DIR ($AULA_ROOT/runs/<task>), UV_NO_SYNC=1. Only one task of a
session may make a data folder; the other tasks wait for it with scripts/wait_data.py.

Resume: each command must continue from its files (the data pipeline makes only missing shards;
training resumes from the last checkpoint in its run folder). When a session stops, `start <job>`
makes a new session (`av-<job>-2`, ...) and starts all its tasks again: each first copies its run
folder down from Drive. The registry and the ledger are also copied to Drive (`state/`), so another
computer can continue: `recover` copies them back.

Rules (the owner's):
- Only the L4 without the owner's go (`--owner-go` for another GPU).
- No session when the balance is below the floor (`--floor`, default 20 units). The balance is
  printed before and after each job.
- Drive: a warning above 40 GB, and no session above 50 GB (`rclone size`).
- The script uses its own Colab CLI state file (runs/colab/cli-sessions.json) and refuses a job that
  is not in its registry: it never touches a session that it did not make.
- Each job's compute units go to runs/colab/ledger.jsonl: the balance before `new` and after `stop`,
  the hours, and the session's rate. `units_estimate` (rate x hours) is the number for one job;
  `balance_delta` also has the other sessions of the account.
- The rclone config holds a Google token. It goes to the VM over `colab ssh` stdin, with mode 600,
  and `stop` deletes it. The script never prints it.

CUDA: the lock has torch and onnxruntime-gpu for CUDA 13 (driver 580 or newer; Colab's L4 has
580.82). `--cuda 12` (or `auto` on an older driver) installs CUDA 12 builds over the lock.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field, fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = REPO_ROOT / "runs" / "colab"
REPO_URL = "https://github.com/lucasavila00/aula-voice.git"
AULA_URL = "https://github.com/lucasavila00/aula.git"
GITHUB_REPO = "lucasavila00/aula-voice"
STATUS_ISSUE = 10
DRIVE = "/content/drive"
DRIVE_ROOT = "/content/drive/MyDrive/aula-voice"
LOCAL_ROOT = "/content/av"
REMOTE = "aula-drive:aula-voice"
RCLONE_CONF = Path.home() / ".config" / "rclone" / "rclone.conf"
RCLONE_VERSION = "v1.76.0"
RCLONE_SHA256 = "b00f00b3266c3764413afe599d3ec316f6f43b3e0ea8a0bc1d186d2133e46df7"  # linux-amd64.zip
# Node for aula's text code (aula_text.py), when the VM has no Node 24.
NODE_VERSION = "v24.18.0"
NODE_SHA256 = "55aa7153f9d88f28d765fcdad5ae6945b5c0f98a36881703817e4c450fa76742"  # linux-x64.tar.xz
VM_REPO = "/content/aula-voice"
VM_AULA = "/content/aula"
VM_JOBS = "/content/jobs"
SESSION_PREFIX = "av-"
GPUS = ("L4", "A100", "H100", "T4", "G4")
DEFAULT_GPU = "L4"  # the owner's pick: bf16, about 2.3 units an hour
BALANCE_FLOOR = 20.0
DRIVE_WARN_GB = 40.0
DRIVE_LIMIT_GB = 50.0
NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")
CUDA13_MIN_DRIVER = 580
CUDA12_TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
CUDA12_ORT = "onnxruntime-gpu[cuda,cudnn]>=1.22,<1.24"
AUTH_ERRORS = re.compile(r"invalid_grant|oauth2|token.*expired|unauthorized|401|403", re.I)


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def hours_between(start: str, end: str) -> float:
    return (dt.datetime.fromisoformat(end) - dt.datetime.fromisoformat(start)).total_seconds() / 3600


# ---------------------------------------------------------------- the Colab CLI and rclone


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


def run(argv: list[str], stdin: str | None = None, timeout: float | None = None) -> Result:
    # A new session (setsid) has no controlling terminal: `colab drivemount` then cannot wait on
    # /dev/tty for a person.
    kwargs = dict(text=True, start_new_session=True, capture_output=True)
    if stdin is None:
        kwargs["stdin"] = subprocess.DEVNULL
    else:
        kwargs["input"] = stdin
    try:
        done = subprocess.run(argv, timeout=timeout, **kwargs)
        return Result(done.returncode, done.stdout, done.stderr)
    except subprocess.TimeoutExpired as error:
        out = error.stdout.decode() if isinstance(error.stdout, bytes) else (error.stdout or "")
        return Result(124, out, "timeout")
    except FileNotFoundError as error:
        return Result(127, "", str(error))


class Colab:
    """Calls `colab --config <our state file> ...`. `runner` is replaced in the tests."""

    def __init__(self, state_dir: Path = STATE_DIR, runner=None, binary: str = "colab"):
        self.config = state_dir / "cli-sessions.json"
        self.binary = binary
        self.runner = runner or (lambda argv, stdin, timeout: run(argv, stdin, timeout))

    def __call__(self, *args: str, stdin: str | None = None, timeout: float | None = 600) -> Result:
        return self.runner([self.binary, "--config", str(self.config), *args], stdin, timeout)

    def usage(self) -> Usage:
        result = self("usage", timeout=60)
        if result.code:
            raise RuntimeError(f"`colab usage` failed: {result.err or result.out}")
        return parse_usage(result.out)

    def ssh(self, session: str, script: str, timeout: float | None = 600) -> Result:
        """Run a bash script on the VM (piped to `colab ssh -s S -- bash`). Keep each call short."""
        return self("ssh", "-s", session, "--", "bash", stdin=script, timeout=timeout)


def rclone_error(text: str) -> str:
    """A clear message for rclone output; the auth case first (rclone's shared Google client_id is
    being retired in 2026: the owner then needs an own client_id)."""
    if AUTH_ERRORS.search(text):
        return (
            "rclone cannot log in to Google Drive (auth). If rclone says its shared client_id was "
            "retired, the owner must make an own client_id: https://rclone.org/drive/#making-your-own-client-id"
            f"\n{text.strip()[-500:]}"
        )
    return f"rclone failed: {text.strip()[-500:]}"


class Rclone:
    """rclone on this computer (the Drive size, the copy of the registry). `runner` for the tests."""

    def __init__(self, remote: str = REMOTE, runner=None):
        self.remote = remote
        self.runner = runner or (lambda argv, stdin, timeout: run(argv, stdin, timeout))

    def __call__(self, *args: str, timeout: float = 600) -> Result:
        return self.runner(["rclone", *args], None, timeout)

    def size_gb(self) -> float:
        result = self("size", "--json", self.remote, timeout=600)
        if result.code:
            raise SystemExit(rclone_error(result.err + result.out))
        return json.loads(result.out)["bytes"] / 1e9


# ---------------------------------------------------------------- the registry and the ledger


@dataclass
class Task:
    name: str
    command: str
    pull: list = field(default_factory=list)
    push: list = field(default_factory=list)
    every: int = 300
    started_at: str = ""


@dataclass
class Job:
    name: str
    session: str
    gpu: str | None
    ref: str
    high_mem: bool = False
    cuda: str = "auto"
    root: str = LOCAL_ROOT
    remote: str | None = REMOTE  # None: the Drive mount (root on Drive)
    aula_ref: str | None = "main"
    created_at: str = ""
    stopped_at: str | None = None
    balance_before: float | None = None
    rate_before: float | None = None
    session_rate: float | None = None
    commit: str | None = None
    tasks: dict = field(default_factory=dict)
    # The earlier sessions of this job (a job that is started again after a stop resumes).
    sessions: list = field(default_factory=list)

    @staticmethod
    def load(value: dict) -> Job:
        known = {f.name for f in fields(Job)}
        value = {k: v for k, v in value.items() if k in known}
        value["tasks"] = {k: Task(**t) for k, t in value.get("tasks", {}).items()}
        return Job(**value)

    def dump(self) -> dict:
        value = dict(self.__dict__)
        value["tasks"] = {k: t.__dict__ for k, t in self.tasks.items()}
        return value


class Registry:
    """runs/colab/jobs.json: the jobs (and so the sessions) that this script made. jobs.json and
    ledger.jsonl are also copied to Drive (state/), when rclone is there."""

    def __init__(self, state_dir: Path = STATE_DIR, rclone: Rclone | None = None):
        self.dir = state_dir
        self.path = state_dir / "jobs.json"
        self.ledger = state_dir / "ledger.jsonl"
        self.rclone = rclone

    def load(self) -> dict[str, Job]:
        if not self.path.exists():
            return {}
        return {k: Job.load(v) for k, v in json.loads(self.path.read_text()).items()}

    def save(self, jobs: dict[str, Job]):
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: v.dump() for k, v in jobs.items()}, indent=1) + "\n")
        tmp.replace(self.path)
        self.mirror(self.path)

    def get(self, name: str) -> Job:
        job = self.load().get(name)
        if job is None:
            raise SystemExit(f"no job {name!r} in {self.path}: this script did not make it, so it will not touch it")
        return job

    def put(self, job: Job):
        jobs = self.load()
        jobs[job.name] = job
        self.save(jobs)

    def record(self, event: str, job: Job, **values) -> dict:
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
        self.mirror(self.ledger)
        return row

    def mirror(self, path: Path):
        if self.rclone is not None and shutil.which("rclone"):
            result = self.rclone("copyto", str(path), f"{self.rclone.remote}/state/{path.name}", timeout=120)
            if result.code:
                print(f"warning: the copy of {path.name} to Drive failed. {rclone_error(result.err)}", file=sys.stderr)

    def recover(self):
        """Copy jobs.json and ledger.jsonl back from Drive (on a new computer)."""
        self.dir.mkdir(parents=True, exist_ok=True)
        for name in ("jobs.json", "ledger.jsonl"):
            result = self.rclone("copyto", f"{self.rclone.remote}/state/{name}", str(self.dir / name), timeout=120)
            if result.code:
                raise SystemExit(rclone_error(result.err))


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


def setup_script(job: Job) -> str:
    """Install rclone, clone the repository (and aula), install the environment. Safe to run again."""
    q = shlex.quote
    lines = ["set -euo pipefail", f"REPO={VM_REPO} REF={q(job.ref)} CUDA_MODE={q(job.cuda)}"]
    if job.remote is None:
        lines.append(f"test -d {DRIVE}/MyDrive || {{ echo 'Google Drive is not mounted' >&2; exit 3; }}")
    else:
        zip_name = f"rclone-{RCLONE_VERSION}-linux-amd64"
        lines += [
            f"if ! rclone version 2>/dev/null | grep -q 'rclone {RCLONE_VERSION}$'; then",
            f"  curl -sSfL -o /tmp/rclone.zip https://downloads.rclone.org/{RCLONE_VERSION}/{zip_name}.zip",
            f"  echo '{RCLONE_SHA256}  /tmp/rclone.zip' | sha256sum -c --quiet",
            f"  unzip -q -o /tmp/rclone.zip -d /tmp && install -m 755 /tmp/{zip_name}/rclone /usr/local/bin/rclone",
            "fi",
            'echo "rclone $(rclone version | head -n1)"',
        ]
    lines += [
        f"NODE={NODE_VERSION}",
        'if [ "$(node --version 2>/dev/null | cut -d. -f1)" != v24 ]; then',
        '  curl -sSfL -o /tmp/node.tar.xz "https://nodejs.org/dist/$NODE/node-$NODE-linux-x64.tar.xz"',
        f"  echo '{NODE_SHA256}  /tmp/node.tar.xz' | sha256sum -c --quiet",
        '  tar -xJf /tmp/node.tar.xz -C /usr/local --strip-components=1 "node-$NODE-linux-x64/bin" "node-$NODE-linux-x64/lib"',
        "fi",
        'echo "node $(node --version)"',
        f"mkdir -p {q(job.root)} {VM_JOBS}",
        "command -v uv >/dev/null || python3 -m pip install -q uv",
        # The VM's Python can be newer than pyproject allows (3.11-3.12): uv installs its own.
        "export UV_PYTHON_DOWNLOADS=automatic",
        "uv python install -q 3.12",
        f'[ -d "$REPO/.git" ] || git clone -q {REPO_URL} "$REPO"',
        'git -C "$REPO" fetch -q origin "$REF"',
        'git -C "$REPO" checkout -q --detach FETCH_HEAD',
        'echo "commit $(git -C "$REPO" rev-parse HEAD)"',
    ]
    if job.aula_ref:
        lines += [
            f"[ -d {VM_AULA}/.git ] || git clone -q --filter=blob:none {AULA_URL} {VM_AULA}",
            f"git -C {VM_AULA} fetch -q origin {q(job.aula_ref)} && git -C {VM_AULA} checkout -q --detach FETCH_HEAD",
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


def task_script(job: Job, task: Task) -> str:
    """The detached script of one task: copy down, run, copy up every N s, at the end and on TERM."""
    q = shlex.quote
    pull = " ".join(q(p) for p in task.pull)
    push = " ".join(q(p) for p in [f"runs/{task.name}", f"logs/{task.name}", *task.push])
    return f"""#!/bin/bash
export AULA_ROOT={q(job.root)} JOB={q(job.name)} TASK={q(task.name)}
export RUN_DIR="$AULA_ROOT/runs/$TASK" UV_NO_SYNC=1 PYTHONUNBUFFERED=1
export HF_HOME="$AULA_ROOT/cache/huggingface"
STATE={VM_JOBS}/{job.name}/{task.name}
LOG="$AULA_ROOT/logs/$TASK/log.txt"
REMOTE={q(job.remote or "")}
mkdir -p "$RUN_DIR" "$(dirname "$LOG")" "$STATE"
say() {{ echo "== $TASK: $* $(date -u +%FT%TZ)" >>"$LOG"; }}
rc() {{
  # rclone, with a clear line in the log when Google Drive refuses the login.
  # --timeout and --contimeout: a hung upload fails and is tried again, so it cannot block the
  # copy loop (on 2 December one upload hung for 33 minutes and no checkpoint reached Drive).
  # --local-no-check-updated: a log that grows during the copy (metrics.jsonl) is copied as it
  # was read, and does not fail the copy.
  if ! out=$(flock {VM_JOBS}/rclone.lock rclone "$@" --timeout 2m --contimeout 30s --local-no-check-updated 2>&1); then
    # A folder that is not on Drive yet (a new run) is an empty folder.
    if echo "$out" | grep -q "directory not found"; then return 0; fi
    echo "$out" | tail -n 5 >>"$LOG"
    if echo "$out" | grep -qiE {q(AUTH_ERRORS.pattern)}; then
      echo "RCLONE AUTH FAILED: Google Drive refuses rclone's login (see AGENTS.md)" | tee "$STATE/alert" >>"$LOG"
    fi
    return 1
  fi
}}
push_one() {{
  local src="$AULA_ROOT/$1" markers="$STATE/markers.txt"
  [ -d "$src" ] || return 0
  # The done markers that exist now go up last, after the files they describe.
  (cd "$src" && find . \\( -name done.json -o -name manifest.json \\) | sed 's|^\\./||') >"$markers"
  rc copy "$src" "$REMOTE/$1" --exclude '*.tmp' --exclude done.json --exclude manifest.json || return 1
  if [ -s "$markers" ]; then rc copy "$src" "$REMOTE/$1" --files-from "$markers" || return 1; fi
  # The tar of a finished set (data build writes it next to the set), and its SHA-256 last.
  for f in "$src.tar" "$src.tar.sha256"; do
    if [ -f "$f" ]; then rc copyto "$f" "$REMOTE/$1${{f#$src}}" || return 1; fi
  done
}}
push() {{ [ -z "$REMOTE" ] && return 0; for p in {push}; do push_one "$p"; done; say "copied up"; }}
pull_set() {{
  # A data set comes down as one tar (<set>.tar and <set>.tar.sha256, issue #39): Drive is slow with
  # many small files. No tar or a wrong SHA-256 stops the job.
  local dst="$AULA_ROOT/$1"
  [ -f "$dst/manifest.json" ] && return 0
  rc copyto "$REMOTE/$1.tar" "$dst.tar" && rc copyto "$REMOTE/$1.tar.sha256" "$dst.tar.sha256" || return 1
  if [ ! -f "$dst.tar" ] || [ ! -f "$dst.tar.sha256" ]; then
    say "$1.tar or $1.tar.sha256 is not on Drive (pack the set: python -m aula_voice.data pack)"; return 1
  fi
  if [ "$(cut -d' ' -f1 "$dst.tar.sha256")" != "$(sha256sum "$dst.tar" | cut -d' ' -f1)" ]; then
    say "the SHA-256 of $1.tar is wrong"; return 1
  fi
  mkdir -p "$dst" && tar -xf "$dst.tar" -C "$dst" && rm -f "$dst.tar" "$dst.tar.sha256"
}}
pull() {{
  [ -z "$REMOTE" ] && return 0
  rc copy "$REMOTE/runs/$TASK" "$RUN_DIR" --exclude '*.tmp' || return 1
  for p in {pull}; do pull_set "$p" || return 1; done
  say "copied down"
}}
pull || {{ say "the copy down failed"; echo 90 >"$STATE/exit_code"; exit 90; }}
( while sleep {task.every}; do push; done ) &
LOOP=$!
cd {VM_REPO}
setsid bash -c {q(task.command)} >>"$LOG" 2>&1 &
CHILD=$!
trap 'say "stopping"; kill -TERM -$CHILD 2>/dev/null; wait $CHILD' TERM
say "started (pid $CHILD)"
wait $CHILD
CODE=$?
trap - TERM
kill $LOOP 2>/dev/null
say "ended with exit code $CODE"
push
echo $CODE >"$STATE/exit_code"
"""


def launch_script(job: Job, task: Task) -> str:
    state = f"{VM_JOBS}/{job.name}/{task.name}"
    body = base64.b64encode(task_script(job, task).encode()).decode()
    return f"""set -euo pipefail
mkdir -p {state}
if [ -f {state}/pid ] && kill -0 "$(cat {state}/pid)" 2>/dev/null; then
  echo "task {task.name} still runs (pid $(cat {state}/pid))" >&2; exit 4
fi
rm -f {state}/exit_code {state}/alert
echo {body} | base64 -d >{state}/task.sh
setsid nohup bash {state}/task.sh </dev/null >{state}/task.out 2>&1 &
echo $! >{state}/pid
echo "started {task.name}: pid $(cat {state}/pid)"
"""


def status_script(job: Job, lines: int) -> str:
    out = []
    for task in job.tasks.values():
        state = f"{VM_JOBS}/{job.name}/{task.name}"
        run_dir = f"{job.root}/runs/{task.name}"
        out.append(f"""echo "### task {task.name}"
if [ -f {state}/pid ] && kill -0 "$(cat {state}/pid)" 2>/dev/null; then echo "state: running";
elif [ -f {state}/exit_code ]; then echo "state: ended, exit code $(cat {state}/exit_code)";
else echo "state: not running"; fi
[ -f {state}/alert ] && echo "ALERT: $(cat {state}/alert)"
echo "last metrics: $(tail -n 1 {run_dir}/metrics.jsonl 2>/dev/null | cut -c1-600)"
echo "newest checkpoints: $(cd {run_dir} 2>/dev/null && find . -name '*.pt' -printf '%T@ %p\\n' | sort -rn | head -n 3 | cut -d' ' -f2 | tr '\\n' ' ')"
echo "--- log (last {lines} lines)"
tail -n {lines} {job.root}/logs/{task.name}/log.txt 2>/dev/null
""")
    out.append("""echo "### GPU"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU"
df -h /content | tail -n1
""")
    return "\n".join(out)


# ---------------------------------------------------------------- the commands


class Harness:
    def __init__(self, colab=None, registry=None, rclone=None, out=print, sleep=time.sleep, gh=None):
        self.colab = colab or Colab()
        self.rclone = rclone or Rclone()
        self.registry = registry or Registry(rclone=self.rclone)
        self.out = out
        self.sleep = sleep
        self.poll_seconds = 15.0
        self.gh = gh or (lambda argv, stdin: run(argv, stdin, 120))

    # --- sessions

    def new(
        self,
        name,
        gpu,
        ref,
        high_mem=False,
        cuda="auto",
        floor=BALANCE_FLOOR,
        owner_go=False,
        drive_mount=False,
        aula_ref="main",
    ) -> Job:
        if not NAME.match(name):
            raise SystemExit(f"job name must match {NAME.pattern}")
        old = self.registry.load().get(name)
        if old is not None and not old.stopped_at:
            if self.alive(old):
                raise SystemExit(f"job {name!r} runs in {old.session}: use status or launch, or stop it first")
            self.lost(old)
        if gpu is not None and gpu not in GPUS:
            raise SystemExit(f"--gpu must be one of {GPUS} (or None for a CPU session)")
        if gpu not in (None, DEFAULT_GPU) and not owner_go:
            raise SystemExit(f"{gpu} needs the owner's go (then pass --owner-go); {DEFAULT_GPU} and CPU do not")
        before = self.colab.usage()
        self.out(f"balance before: {before.balance} units (account rate {before.rate}/h)")
        if before.balance < floor:
            raise SystemExit(f"the balance {before.balance} is below the floor {floor}: no session is made. Report it.")
        if not drive_mount:
            self.drive_size(stop_above_limit=True)
        earlier, tasks = [], {}
        if old is not None:
            # Start the job again: its tasks continue from their files on Drive.
            earlier = old.sessions + [
                {
                    "session": old.session,
                    "created_at": old.created_at,
                    "stopped_at": old.stopped_at,
                    "commit": old.commit,
                }
            ]
            tasks = old.tasks
            self.out(
                f"job {name} starts again (session {len(earlier) + 1}) with its tasks: {', '.join(tasks) or 'none'}"
            )
        job = Job(
            name,
            SESSION_PREFIX + name + (f"-{len(earlier) + 1}" if earlier else ""),
            gpu,
            ref,
            high_mem,
            cuda,
            DRIVE_ROOT if drive_mount else LOCAL_ROOT,
            None if drive_mount else REMOTE,
            aula_ref,
            created_at=now(),
            balance_before=before.balance,
            rate_before=before.rate,
            tasks=tasks,
            sessions=earlier,
        )
        args = ["new", "-s", job.session] + (["--gpu", gpu] if gpu else []) + (["--high-mem"] if high_mem else [])
        # Write the job first: if `new` half-works, `stop` can still release the session.
        self.registry.put(job)
        result = self.colab(*args, timeout=900)
        if result.code:
            self.out(result.out + result.err)
            job.stopped_at = now()
            self.registry.put(job)
            raise SystemExit(f"`colab new` failed (exit {result.code}): no session")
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
        self.out(f"the session {job.session} is gone. `start {job.name}` makes a new session that resumes its tasks")
        self.post(job, f"The session `{job.session}` stopped (found by `status`). Resume: `{resume_command(job)}`")

    def drive_size(self, stop_above_limit=False) -> float | None:
        try:
            gb = self.rclone.size_gb()
        except SystemExit as error:
            if stop_above_limit:
                raise
            self.out(str(error))
            return None
        self.out(f"Drive ({self.rclone.remote}): {gb:.2f} GB of {DRIVE_LIMIT_GB:.0f} GB")
        if gb > DRIVE_LIMIT_GB and stop_above_limit:
            raise SystemExit(f"Drive has {gb:.1f} GB, above the limit of {DRIVE_LIMIT_GB:.0f} GB: no session is made")
        if gb > DRIVE_WARN_GB:
            self.out(f"WARNING: Drive has {gb:.1f} GB, above {DRIVE_WARN_GB:.0f} GB (limit {DRIVE_LIMIT_GB:.0f})")
        return gb

    def mount(self, name: str, consent_wait: float = 180) -> bool:
        """The Drive mount option. Colab's Drive grant is per VM: on a new session the CLI opens a
        consent tab. It has no terminal here, so it does not wait for the click and the first try
        fails: we wait for the click (or `touch runs/colab/drive-granted`), then try once more."""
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

    def send_rclone_config(self, job: Job):
        """The rclone config (with its token) goes over ssh stdin, never to the screen or a log."""
        if not RCLONE_CONF.exists():
            raise SystemExit(f"no rclone config at {RCLONE_CONF}: set up the remote first (AGENTS.md)")
        result = self.colab(
            "ssh",
            "-s",
            job.session,
            "--",
            "bash",
            "-c",
            "umask 077 && mkdir -p ~/.config/rclone && cat >~/.config/rclone/rclone.conf",
            stdin=RCLONE_CONF.read_text(),
            timeout=120,
        )
        if result.code:
            raise SystemExit(f"cannot send the rclone config (exit {result.code})")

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

    def setup(self, name: str) -> str | None:
        job = self.registry.get(name)
        if job.remote is not None:
            self.send_rclone_config(job)
        log = self.detached(job, "setup", setup_script(job))
        found = re.search(r"^commit ([0-9a-f]{40})$", log, re.M)
        job.commit = found.group(1) if found else None
        self.registry.put(job)
        self.registry.record("setup", job, ref=job.ref, commit=job.commit)
        return job.commit

    # --- tasks

    def launch(self, name: str, task: Task, post=True):
        if not NAME.match(task.name):
            raise SystemExit(f"task name must match {NAME.pattern}")
        job = self.registry.get(name)
        if job.stopped_at:
            raise SystemExit(f"job {name} is stopped: `start {name}` first")
        task.started_at = now()
        job.tasks[task.name] = task
        self.registry.put(job)
        result = self.colab.ssh(job.session, launch_script(job, task), timeout=120)
        self.out(result.out + result.err)
        if result.code:
            raise SystemExit(f"launch of {task.name} failed (exit {result.code})")
        self.registry.record("launch", job, task=task.name, command=task.command, commit=job.commit)
        if post:
            self.post(job, f"Task `{task.name}` started in `{job.session}`.")

    def start(
        self,
        name,
        gpu,
        ref,
        task: Task | None,
        high_mem=False,
        cuda="auto",
        floor=BALANCE_FLOOR,
        owner_go=False,
        drive_mount=False,
        aula_ref="main",
    ):
        job = self.new(name, gpu, ref, high_mem, cuda, floor, owner_go, drive_mount, aula_ref)
        if drive_mount and not self.mount(name):
            raise SystemExit(
                f"stopped before setup: Drive is not mounted. The session {job.session} runs "
                f"(and costs units) until `stop {name}`"
            )
        self.setup(name)
        job = self.registry.get(name)
        for old in list(job.tasks.values()):
            if task is None or old.name != task.name:
                self.launch(name, old, post=False)
        if task is not None:
            self.launch(name, task, post=False)
        job = self.registry.get(name)
        again = f" (session {len(job.sessions) + 1}: the tasks resume from Drive)" if job.sessions else ""
        self.post(job, f"Job started{again}.")

    # --- state

    def task_states(self, job: Job, lines=30) -> str:
        result = self.colab.ssh(job.session, status_script(job, lines), timeout=300)
        return result.out + result.err

    def status(self, name: str, lines=30, post=False):
        job = self.registry.get(name)
        self.out(f"job {name}: session {job.session}, {job.gpu or 'CPU'}, ref {job.ref}, commit {job.commit}")
        if job.stopped_at:
            self.out(f"stopped at {job.stopped_at}. Resume: {resume_command(job)}")
            if post:
                self.post(job, "Stopped.")
            return
        if not self.alive(job):
            self.lost(job)
            return
        states = self.task_states(job, lines)
        self.out(states)
        usage = self.colab.usage()
        hours = hours_between(job.created_at, now())
        units = round(hours * (job.session_rate or 0), 3)
        self.out(f"units: balance {usage.balance}, this session {job.session_rate}/h for {hours:.2f} h = about {units}")
        if job.remote:
            self.drive_size()
        if post:
            short = self.task_states(job, 5)
            self.post(
                job,
                f"Running for {hours:.2f} h, about {units} units. Balance {usage.balance}.\n\n"
                f"```\n{short.strip()[-3500:]}\n```",
            )

    def post(self, job: Job, text: str):
        """A status comment on issue #10, from this computer's `gh` (not from the VM)."""
        tasks = (
            "\n".join(
                f"- `{t.name}`: `{t.command[:300]}` (run folder `{job.remote or job.root}/runs/{t.name}`)"
                for t in job.tasks.values()
            )
            or "- no task"
        )
        body = (
            f"**{job.name}** (`{job.session}`, {job.gpu or 'CPU'}, ref `{job.ref}`, commit `{job.commit}`)\n\n"
            f"{text}\n\nTasks:\n{tasks}\n\nResume: `{resume_command(job)}`\n\n"
            "🤖 Generated with [Claude Code](https://claude.com/claude-code)"
        )
        result = self.gh(["gh", "issue", "comment", str(STATUS_ISSUE), "-R", GITHUB_REPO, "--body-file", "-"], body)
        if result.code:
            self.out(f"warning: no status comment on #{STATUS_ISSUE}: {result.err.strip()[-300:]}")

    def fetch(self, name: str, paths: list[str], dest: Path | None = None) -> Path:
        """Download the given files or folders of the VM (as .tar.gz) to runs/colab/<job>/."""
        job = self.registry.get(name)
        dest = dest or self.registry.dir / name
        dest.mkdir(parents=True, exist_ok=True)
        q = shlex.quote
        for number, remote in enumerate(paths):
            target = f"{VM_JOBS}/{job.name}/fetch-{number}.tar.gz"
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

    def stop(self, name: str, wait: float = 180) -> dict:
        """Stop the tasks (each copies up its files), delete the rclone config, stop the session."""
        job = self.registry.get(name)
        if job.stopped_at:
            raise SystemExit(f"job {name} was stopped at {job.stopped_at}")
        if job.tasks and self.alive(job):
            states = " ".join(f"{VM_JOBS}/{job.name}/{t}" for t in job.tasks)
            self.colab.ssh(
                job.session,
                f"for s in {states}; do [ -f $s/pid ] && kill -TERM $(cat $s/pid) 2>/dev/null; done; true\n",
                timeout=120,
            )
            waited = 0.0
            while waited < wait:
                left = self.colab.ssh(
                    job.session,
                    f"for s in {states}; do [ -f $s/pid ] && kill -0 $(cat $s/pid) "
                    "2>/dev/null && echo running; done; true\n",
                    timeout=120,
                )
                if "running" not in left.out:
                    break
                self.sleep(self.poll_seconds)
                waited += self.poll_seconds
            self.out(self.task_states(job, 4))
        if job.remote is not None:
            self.colab.ssh(job.session, "rm -f ~/.config/rclone/rclone.conf\n", timeout=120)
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
        self.out(f"balance after: {after.balance if after else '?'} units (it can update some minutes later)")
        self.post(
            job,
            f"Stopped. {row.get('hours')} h, about {row.get('units_estimate')} units. "
            f"Balance {row.get('balance_after')}.",
        )
        return row


def resume_command(job: Job) -> str:
    gpu = f"--gpu {job.gpu}" if job.gpu else "--cpu"
    mount = " --drive-mount" if job.remote is None else ""
    return f"uv run python scripts/colab_job.py start {job.name} {gpu} --ref {job.ref}{mount}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)

    def task_options(p, required):
        p.add_argument("--task", required=required, help="the task name: its run folder is runs/<task>")
        p.add_argument("--cmd", dest="command", required=required, help="the shell command, run in the repository")
        p.add_argument("--pull", action="append", default=[], help="a finished data set under AULA_ROOT; it comes down as <set>.tar")
        p.add_argument("--push", action="append", default=[], help="a folder under AULA_ROOT to copy up too")
        p.add_argument("--every", type=int, default=300, help="seconds between the copies up")

    p = sub.add_parser("start", help="new + setup + launch (or: start a stopped job again, with its tasks)")
    p.add_argument("job")
    kind = p.add_mutually_exclusive_group()
    kind.add_argument("--gpu", choices=GPUS, default=DEFAULT_GPU, help=f"default {DEFAULT_GPU}")
    kind.add_argument("--cpu", action="store_true", help="a CPU session (no GPU)")
    p.add_argument("--ref", required=True, help="the branch or commit of this repository to clone")
    p.add_argument("--high-mem", action="store_true")
    p.add_argument("--cuda", choices=("auto", "12", "13"), default="auto")
    p.add_argument("--floor", type=float, default=BALANCE_FLOOR, help="no session below this balance")
    p.add_argument("--owner-go", action="store_true", help="the owner gave the go for a GPU other than L4")
    p.add_argument("--drive-mount", action="store_true", help="mount Drive instead of rclone (a click per session)")
    p.add_argument("--aula-ref", default="main", help="the aula branch or commit to clone ('' for none)")
    task_options(p, required=False)
    p = sub.add_parser("launch", help="start one more task in the job's session")
    p.add_argument("job")
    task_options(p, required=True)
    p = sub.add_parser("status", help="each task's state, metrics, checkpoints and log; GPU; units; Drive size")
    p.add_argument("job")
    p.add_argument("-n", "--lines", type=int, default=30)
    p.add_argument("--post", action="store_true", help=f"also post it on issue #{STATUS_ISSUE}")
    p = sub.add_parser("fetch", help="download files or folders of the VM to runs/colab/<job>/")
    p.add_argument("job")
    p.add_argument("--path", action="append", default=[], required=True)
    p = sub.add_parser("mount", help="mount Google Drive (the --drive-mount option)")
    p.add_argument("job")
    p.add_argument("--consent-wait", type=float, default=180)
    sub.add_parser("stop", help="stop the tasks (they copy up), then the session; write the units").add_argument("job")
    sub.add_parser("list", help="the jobs of the registry")
    sub.add_parser("recover", help="copy the registry and the ledger back from Drive (a new computer)")
    args = parser.parse_args(argv)

    h = Harness()
    a = args.action
    task = None
    if getattr(args, "command", None):
        if not args.task:
            parser.error("--cmd needs --task")
        task = Task(args.task, args.command, args.pull, args.push, args.every)
    if a == "start":
        h.start(
            args.job,
            None if args.cpu else args.gpu,
            args.ref,
            task,
            args.high_mem,
            args.cuda,
            args.floor,
            args.owner_go,
            args.drive_mount,
            args.aula_ref or None,
        )
    elif a == "launch":
        h.launch(args.job, task)
    elif a == "status":
        h.status(args.job, args.lines, args.post)
    elif a == "fetch":
        h.fetch(args.job, args.path)
    elif a == "mount":
        sys.exit(0 if h.mount(args.job, args.consent_wait) else 1)
    elif a == "stop":
        h.stop(args.job)
    elif a == "recover":
        h.registry.recover()
        print(f"copied to {h.registry.dir}")
    elif a == "list":
        for job in h.registry.load().values():
            state = "stopped " + job.stopped_at if job.stopped_at else "live"
            print(f"{job.name}\t{job.session}\t{job.gpu or 'CPU'}\t{','.join(job.tasks)}\t{job.created_at}\t{state}")


if __name__ == "__main__":
    main()
