"""The Colab job script, with fake `colab`, `rclone` and `gh` commands (no session is made)."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from aula_voice.data.pack import pack

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("colab_job", ROOT / "scripts" / "colab_job.py")
cj = importlib.util.module_from_spec(spec)
sys.modules["colab_job"] = cj
spec.loader.exec_module(cj)

USAGE = "Current balance: {:.2f} compute units\nUsage rate: {:.2f}/hr\nActive assignments: {}"
SHA = "a" * 40


class FakeColab:
    """Answers like the CLI. The balance and rate change when a session is made."""

    def __init__(self, mounted=True, balance=240.0):
        self.balance, self.rate, self.count = balance, 0.0, 0
        self.mounted = mounted
        self.calls = []
        self.polls = 0
        self.live = set()

    def __call__(self, argv, stdin, timeout):
        assert argv[0] == "colab" and argv[1] == "--config"
        args = argv[3:]
        self.calls.append((args, stdin))
        command = args[0]
        if command == "usage":
            return cj.Result(0, USAGE.format(self.balance, self.rate, self.count))
        if command == "sessions":
            return cj.Result(0, "".join(f"[{n}] m-s-x | Hardware: GPU\n" for n in self.live) or "No active sessions")
        if command == "new":
            self.live.add(args[2])
            self.rate += 2.33 if "--gpu" in args else 0.08
            self.count += 1
            return cj.Result(0, "created")
        if command == "stop":
            self.live.discard(args[2])
            self.balance -= 2.5
            self.rate, self.count = 0.0, 0
            return cj.Result(0, "stopped")
        if command == "drivemount":
            return cj.Result(0, "" if self.mounted else "Please visit:\n\nhttps://example.test/consent\n")
        if command == "ssh":
            script = stdin or ""
            if "rclone.conf" in args[-1]:
                return cj.Result(0, "")
            if script.startswith("test -d"):
                return cj.Result(0, "mounted\n" if self.mounted else "")
            if script.startswith("cat ") and "setup.code" in script:  # a poll of the detached setup
                self.polls += 1
                return cj.Result(0, "0\n---\nbuild 13\n" if self.polls % 2 == 0 else "---\nResolved\n")
            if script.startswith("cat ") and "setup.log" in script:
                return cj.Result(0, f"commit {SHA}\ndriver 580.1\nbuild 13\n")
            return cj.Result(0, "ok\n")
        if command == "download":
            Path(args[-1]).write_text("x")
            return cj.Result(0, "")
        raise AssertionError(args)


class FakeRclone:
    def __init__(self, gb=1.0):
        self.gb = gb

    def __call__(self, argv, stdin, timeout):
        if argv[1] == "size":
            return cj.Result(0, json.dumps({"count": 1, "bytes": int(self.gb * 1e9)}))
        return cj.Result(0, "")


def harness(tmp_path, gb=1.0, **kwargs):
    # A fake rclone config: the tests never read the real one.
    tmp_path.mkdir(parents=True, exist_ok=True)
    cj.RCLONE_CONF = tmp_path / "rclone.conf"
    cj.RCLONE_CONF.write_text("[aula-drive]\ntype = drive\ntoken = fake\n")
    fake = FakeColab(**kwargs)
    rclone = cj.Rclone(runner=FakeRclone(gb))
    posts, lines = [], []
    h = cj.Harness(
        cj.Colab(tmp_path, runner=fake),
        cj.Registry(tmp_path, rclone=None),
        rclone,
        out=lines.append,
        sleep=lambda s: None,
        gh=lambda argv, stdin: posts.append(stdin) or cj.Result(0, ""),
    )
    h.posts = posts
    return h, fake, lines


def task(name="run1", command="echo hi"):
    return cj.Task(name, command, pull=["data/sets/full"])


def test_parse_usage():
    usage = cj.parse_usage(USAGE.format(239.98, 0.08, 1))
    assert (usage.balance, usage.rate, usage.assignments) == (239.98, 0.08, 1)
    with pytest.raises(ValueError):
        cj.parse_usage("error")


def test_drive_auth_url():
    assert cj.drive_auth_url("[colab] REQUIRED\nPlease visit:\n\nhttps://x.test/a?b=1\n") == "https://x.test/a?b=1"
    assert cj.drive_auth_url("Mounted at /content/drive") is None


def test_rclone_auth_error_is_clear():
    assert "client_id" in cj.rclone_error("oauth2: cannot fetch token: 400 Bad Request invalid_grant")
    assert cj.rclone_error("directory not found").startswith("rclone failed")


def test_start_two_tasks_and_stop(tmp_path):
    h, fake, _ = harness(tmp_path)
    h.start("runs", "L4", "main", task("run1"))
    h.launch("runs", task("run0", "bash run0.sh"))
    job = h.registry.get("runs")
    assert job.session == "av-runs" and job.session_rate == 2.33 and job.commit == SHA
    assert set(job.tasks) == {"run1", "run0"} and job.remote == cj.REMOTE and job.root == cj.LOCAL_ROOT
    assert fake.calls[1][0] == ["new", "-s", "av-runs", "--gpu", "L4"]
    # The rclone config goes over ssh stdin, once.
    sent = [stdin for args, stdin in fake.calls if args[0] == "ssh" and "rclone.conf" in args[-1]]
    assert sent == ["[aula-drive]\ntype = drive\ntoken = fake\n"]
    assert h.colab.config == tmp_path / "cli-sessions.json"  # the isolated state file of the CLI
    row = h.stop("runs")
    assert row["balance_delta"] == 2.5 and row["session_rate"] == 2.33 and row["commit"] == SHA
    scripts = [stdin for args, stdin in fake.calls if args[0] == "ssh" and stdin]
    assert any("kill -TERM" in s for s in scripts) and any("rm -f ~/.config/rclone/rclone.conf" in s for s in scripts)
    events = [json.loads(line)["event"] for line in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert events == ["new", "setup", "launch", "launch", "stop"]
    assert len(h.posts) == 3 and all("Resume: `uv run --frozen python scripts/colab_job.py start runs" in p for p in h.posts)
    with pytest.raises(SystemExit):
        h.stop("runs")


def test_never_touches_other_sessions(tmp_path):
    h, fake, _ = harness(tmp_path)
    for action in (h.stop, h.status, h.mount):
        with pytest.raises(SystemExit):
            action("m-s-use4a7-2tk1r8yr93pbd")
    assert fake.calls == []


def test_names(tmp_path):
    h, _, _ = harness(tmp_path)
    for bad in ("Data", "a b", "x;rm", "-x"):
        with pytest.raises(SystemExit):
            h.new(bad, None, "main")
    h.new("cpu-test", None, "main")
    with pytest.raises(SystemExit, match="runs in"):
        h.new("cpu-test", None, "main")
    with pytest.raises(SystemExit, match="task name"):
        h.launch("cpu-test", cj.Task("Bad Name", "x"))


def test_floor_gpu_rule_and_drive_limit(tmp_path):
    h, fake, lines = harness(tmp_path, balance=19.5)
    with pytest.raises(SystemExit, match="below the floor"):
        h.new("low", "L4", "main")
    assert [args[0] for args, _ in fake.calls] == ["usage"] and "low" not in h.registry.load()
    assert any("balance before: 19.5" in line for line in lines)
    h, fake, _ = harness(tmp_path / "b")
    with pytest.raises(SystemExit, match="owner's go"):
        h.new("big", "A100", "main")
    assert fake.calls == []
    h.new("big", "A100", "main", owner_go=True)
    h, fake, lines = harness(tmp_path / "c", gb=45)
    h.new("warn", "L4", "main")
    assert any("WARNING" in line for line in lines)
    h, fake, _ = harness(tmp_path / "d", gb=51)
    with pytest.raises(SystemExit, match="above the limit"):
        h.new("full", "L4", "main")
    assert not any(args[0] == "new" for args, _ in fake.calls)


def test_refused_allocation_leaves_no_live_job(tmp_path):
    h, fake, _ = harness(tmp_path)
    real = fake.__call__

    def refuse(argv, stdin, timeout):
        if argv[3] == "new":
            return cj.Result(1, "Allocation refused (precondition failed)")
        return real(argv, stdin, timeout)

    h.colab.runner = refuse
    with pytest.raises(SystemExit, match="no session"):
        h.new("second", "L4", "main")
    assert h.registry.get("second").stopped_at


def test_lost_session_and_resume_with_all_tasks(tmp_path):
    h, fake, lines = harness(tmp_path)
    h.start("runs", "L4", "main", task("run1", "train"))
    h.launch("runs", task("run0", "bash run0.sh"))
    fake.live.clear()  # Colab stopped the session
    h.status("runs")
    job = h.registry.get("runs")
    assert job.stopped_at and any("is gone" in line for line in lines)
    events = [json.loads(line)["event"] for line in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert events[-1] == "lost"
    before = len(fake.calls)
    h.start("runs", "L4", "main", None)
    job = h.registry.get("runs")
    assert job.session == "av-runs-2" and job.stopped_at is None and set(job.tasks) == {"run1", "run0"}
    assert job.sessions[0]["session"] == "av-runs"
    launched = [stdin for args, stdin in fake.calls[before:] if args[0] == "ssh" and stdin and "task.sh" in stdin]
    assert len(launched) == 2  # both tasks start again
    assert "starts again" in " ".join(lines) and "resume from Drive" in h.posts[-1]


def test_mount_waits_for_the_click_then_retries(tmp_path):
    h, fake, lines = harness(tmp_path, mounted=False)
    h.new("m", None, "main", drive_mount=True)
    real = fake.__call__
    tries = []

    def granted_after_first(argv, stdin, timeout):
        if argv[3] == "drivemount":
            tries.append(1)
            if len(tries) == 1:  # the consent URL; the person clicks Allow while we wait
                return cj.Result(0, "Please visit:\n\nhttps://example.test/consent\n")
            fake.mounted = True
        return real(argv, stdin, timeout)

    h.colab.runner = granted_after_first
    assert h.mount("m", consent_wait=10)
    assert any("one click" in line for line in lines) and len(tries) == 2


def test_scripts_are_valid_bash(tmp_path):
    job = cj.Job("j", "av-j", "L4", "main", tasks={"run1": task()})
    for script in (
        cj.setup_script(job),
        cj.setup_script(cj.Job("j", "av-j", "L4", "main", remote=None, root=cj.DRIVE_ROOT, aula_ref=None)),
        cj.launch_script(job, cj.Task("t", "echo 'quoted' \"$AULA_ROOT\" && false")),
        cj.task_script(job, task()),
        cj.status_script(job, 20),
        cj.detached_script("/tmp/x", "setup", "echo"),
    ):
        path = tmp_path / "s.sh"
        path.write_text(script)
        assert subprocess.run(["bash", "-n", str(path)]).returncode == 0


FAKE_RCLONE = """#!/bin/bash
# rclone copy between folders; the remote "drive:" is the folder DRIVE.
echo "rclone $*" >>"$DRIVE.log"
cmd=$1; src=${2/drive:/$DRIVE/}; dst=${3/drive:/$DRIVE/}; shift 3
if [ "$cmd" = copyto ]; then
  if [ ! -f "$src" ]; then echo "ERROR : error reading source root directory: directory not found" >&2; exit 3; fi
  mkdir -p "$(dirname "$dst")"; cp "$src" "$dst"; exit $?
fi
[ "$cmd" = copy ] || exit 0
if [ ! -d "$src" ]; then echo "ERROR : error reading source root directory: directory not found" >&2; exit 3; fi
mkdir -p "$dst"
if [ "$1" = --files-from ]; then
  list=$(find . -maxdepth 0 >/dev/null; cat "$2")
  for f in $list; do mkdir -p "$dst/$(dirname "$f")"; cp "$src/$f" "$dst/$f"; done
  exit 0
fi
markers=yes
case "$*" in *"--exclude done.json"*) markers=no ;; esac
(cd "$src" && find . -type f ! -name '*.tmp') | while read -r f; do
  base=$(basename "$f")
  if [ $markers = no ] && { [ "$base" = done.json ] || [ "$base" = manifest.json ]; }; then continue; fi
  mkdir -p "$dst/$(dirname "$f")"; cp "$src/$f" "$dst/$f"
done
"""


def vm(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "rclone").write_text(FAKE_RCLONE)
    (bin_dir / "rclone").chmod(0o755)
    monkeypatch.setattr(cj, "VM_JOBS", str(tmp_path / "jobs"))
    monkeypatch.setattr(cj, "VM_REPO", str(tmp_path))
    (tmp_path / "jobs").mkdir()
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "DRIVE": str(tmp_path / "drive")}


def test_task_runs_copies_and_resumes(tmp_path, monkeypatch):
    """The task script on this machine: VM paths in tmp_path, a folder as the Drive remote."""
    env = vm(tmp_path, monkeypatch)
    drive = tmp_path / "drive"
    built = tmp_path / "built"
    (built / "shards" / "0").mkdir(parents=True)
    (built / "shards" / "0" / "audio.npy").write_text("pcm")
    (built / "shards" / "0" / "done.json").write_text("{}")
    (built / "manifest.json").write_text('{"complete": true}')
    (drive / "data" / "sets").mkdir(parents=True)
    pack(built, drive / "data" / "sets" / "s.tar")
    root = tmp_path / "vm"
    job = cj.Job("j", "av-j", None, "main", root=str(root), remote="drive:")
    # The command reads the data, writes a checkpoint and a half shard (no done.json yet), exits 3.
    command = (
        'test -f $AULA_ROOT/data/sets/s/shards/0/done.json && echo "data ok" && '
        "echo step-1 >$RUN_DIR/last.pt && mkdir -p $AULA_ROOT/data/sets/s/shards/1 && "
        "echo half >$AULA_ROOT/data/sets/s/shards/1/audio.npy && exit 3"
    )
    t = cj.Task("run1", command, pull=["data/sets/s"], push=["data/sets/s"], every=3600)
    script = tmp_path / "task.sh"
    script.write_text(cj.task_script(job, t))
    subprocess.run(["bash", str(script)], check=True, timeout=60, env=env)
    state = tmp_path / "jobs" / "j" / "run1"
    assert (state / "exit_code").read_text().strip() == "3"
    task_log = (root / "logs" / "run1" / "log.txt").read_text()
    assert "data ok" in task_log and "ended with exit code 3" in task_log and "copied up" in task_log
    assert (drive / "runs" / "run1" / "last.pt").read_text() == "step-1\n"
    assert (drive / "logs" / "run1" / "log.txt").exists()
    assert (drive / "data" / "sets" / "s" / "shards" / "1" / "audio.npy").exists()
    assert not (drive / "data" / "sets" / "s" / "shards" / "1" / "done.json").exists()
    # A new session: the run folder comes back down before the command runs.
    root2 = tmp_path / "vm2"
    job2 = cj.Job("j", "av-j-2", None, "main", root=str(root2), remote="drive:")
    script.write_text(cj.task_script(job2, cj.Task("run1", "cat $RUN_DIR/last.pt", every=3600)))
    subprocess.run(["bash", str(script)], check=True, timeout=60, env=env)
    assert "step-1" in (root2 / "logs" / "run1" / "log.txt").read_text()


def test_pull_unpacks_a_set_tar(tmp_path, monkeypatch):
    """A set comes down only as its tar; no tar or a wrong SHA-256 stops the pull."""
    env = vm(tmp_path, monkeypatch)
    built = tmp_path / "built"
    (built / "shards" / "0").mkdir(parents=True)
    (built / "shards" / "0" / "audio.npy").write_text("pcm")
    (built / "manifest.json").write_text('{"complete": true}')
    (tmp_path / "drive" / "data").mkdir(parents=True)
    t = cj.Task("run1", "cat $AULA_ROOT/data/s/shards/0/audio.npy", pull=["data/s"], every=3600)
    # The set folder alone on Drive (no tar): the job stops.
    shutil.copytree(built, tmp_path / "drive" / "data" / "s")
    job = cj.Job("j", "av-j", None, "main", root=str(tmp_path / "vm0"), remote="drive:")
    subprocess.run(["bash", "-c", cj.task_script(job, t)], timeout=60, env=env)
    assert (tmp_path / "jobs" / "j" / "run1" / "exit_code").read_text().strip() == "90"
    assert "data/s.tar or data/s.tar.sha256 is not on Drive" in (tmp_path / "vm0" / "logs" / "run1" / "log.txt").read_text()
    assert not (tmp_path / "vm0" / "data" / "s").exists()
    # With the tar.
    pack(built, tmp_path / "drive" / "data" / "s.tar")
    job = cj.Job("j", "av-j", None, "main", root=str(tmp_path / "vm"), remote="drive:")
    subprocess.run(["bash", "-c", cj.task_script(job, t)], check=True, timeout=60, env=env)
    assert "pcm" in (tmp_path / "vm" / "logs" / "run1" / "log.txt").read_text()
    assert sorted(p.name for p in (tmp_path / "vm" / "data").iterdir()) == ["s"]
    # A tar with another SHA-256.
    (tmp_path / "drive" / "data" / "s.tar.sha256").write_text("0" * 64 + "  s.tar\n")
    job = cj.Job("j", "av-j", None, "main", root=str(tmp_path / "vm2"), remote="drive:")
    subprocess.run(["bash", "-c", cj.task_script(job, t)], timeout=60, env=env)
    assert (tmp_path / "jobs" / "j" / "run1" / "exit_code").read_text().strip() == "90"
    assert not (tmp_path / "vm2" / "data" / "s").exists()
    assert "the SHA-256 of data/s.tar is wrong" in (tmp_path / "vm2" / "logs" / "run1" / "log.txt").read_text()


def test_done_markers_go_up_last(tmp_path, monkeypatch):
    """A shard that gets its done.json during an upload: its done.json waits for the next upload."""
    env = vm(tmp_path, monkeypatch)
    job = cj.Job("j", "av-j", None, "main", root=str(tmp_path / "vm"), remote="drive:")
    t = cj.Task("data", "true", push=["data/sets/s"], every=3600)
    script = cj.task_script(job, t)
    shard = tmp_path / "vm" / "data" / "sets" / "s" / "shards" / "0"
    shard.mkdir(parents=True)
    (shard / "audio.npy").write_text("pcm")
    (shard / "done.json").write_text("{}")
    (shard / "rows.jsonl.tmp").write_text("half")
    (tmp_path / "vm" / "data" / "sets" / "s.tar").write_text("tar")
    (tmp_path / "vm" / "data" / "sets" / "s.tar.sha256").write_text("x  s.tar\n")
    subprocess.run(["bash", "-c", script], check=True, timeout=60, env=env)
    log = (tmp_path / "drive.log").read_text().splitlines()
    copies = [line for line in log if "data/sets/s" in line and line.startswith("rclone copy " + str(tmp_path / "vm"))]
    assert "--exclude done.json" in copies[0] and "--files-from" in copies[1]
    up = tmp_path / "drive" / "data" / "sets" / "s" / "shards" / "0"
    assert (up / "done.json").exists() and (up / "audio.npy").exists() and not (up / "rows.jsonl.tmp").exists()
    # The tar of a finished set goes up next to the set, its SHA-256 after it.
    assert (tmp_path / "drive" / "data" / "sets" / "s.tar").read_text() == "tar"
    tars = [line for line in log if line.startswith("rclone copyto")]
    # The destination is the 4th word: the rclone flags come after it.
    assert tars[0].split()[3].endswith("data/sets/s.tar") and tars[1].split()[3].endswith("data/sets/s.tar.sha256")


def test_task_stops_on_term_and_copies_up(tmp_path, monkeypatch):
    env = vm(tmp_path, monkeypatch)
    job = cj.Job("j", "av-j", None, "main", root=str(tmp_path / "vm"), remote="drive:")
    t = cj.Task("run1", "echo saved >$RUN_DIR/last.pt; sleep 60", every=3600)
    script = tmp_path / "task.sh"
    script.write_text(cj.task_script(job, t))
    process = subprocess.Popen(["bash", str(script)], env=env)
    for _ in range(200):
        if (tmp_path / "vm" / "runs" / "run1" / "last.pt").exists():
            break
        time.sleep(0.05)
    time.sleep(0.2)
    process.terminate()
    process.wait(timeout=30)
    assert (tmp_path / "drive" / "runs" / "run1" / "last.pt").read_text() == "saved\n"
    assert (tmp_path / "jobs" / "j" / "run1" / "exit_code").exists()


def test_detached_script_runs(tmp_path):
    directory = tmp_path / "jobs" / "j"
    start = cj.detached_script(str(directory), "setup", "echo one\nexit 5\n")
    out = subprocess.run(["bash", "-c", start], capture_output=True, text=True, timeout=30)
    assert out.stdout.strip() == "started"
    for _ in range(100):
        if (directory / "setup.code").exists():
            break
        time.sleep(0.05)
    assert (directory / "setup.code").read_text().strip() == "5"
    assert (directory / "setup.log").read_text() == "one\n"


def test_cuda_switch(tmp_path, monkeypatch):
    """The setup script picks the CPU group, CUDA 13 or CUDA 12 from the driver."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls"
    for name in ("uv", "git", "corepack"):
        (bin_dir / name).write_text(f'#!/bin/bash\necho "{name} $*" >>{log}\n')
        (bin_dir / name).chmod(0o755)
    (bin_dir / "node").write_text("#!/bin/bash\necho v24.18.0\n")  # Node 24 is there: no download
    (bin_dir / "node").chmod(0o755)
    monkeypatch.setattr(cj, "VM_REPO", str(tmp_path / "repo"))
    monkeypatch.setattr(cj, "VM_JOBS", str(tmp_path / "jobs"))
    (tmp_path / "repo" / ".git").mkdir(parents=True)

    def build(driver, mode):
        # No driver: an nvidia-smi that prints nothing (this machine may have a real one).
        smi = bin_dir / "nvidia-smi"
        smi.write_text(f"#!/bin/bash\necho {driver or ''}\n")
        smi.chmod(0o755)
        log.write_text("")
        job = cj.Job("j", "av-j", "L4", "main", cuda=mode, root=str(tmp_path / "av"), remote=None, aula_ref=None)
        script = cj.setup_script(job).replace(f"test -d {cj.DRIVE}/MyDrive ||", "true ||")
        out = subprocess.run(
            ["bash", "-c", script], capture_output=True, text=True, env={"PATH": f"{bin_dir}:/usr/bin:/bin"}
        )
        assert out.returncode == 0, out.stderr
        return out.stdout, log.read_text()

    out, calls = build(None, "auto")
    assert "build cpu" in out and "--group cpu" in calls
    out, calls = build("580.65.06", "auto")
    assert "build 13" in out and "--group gpu " in calls and "pnpm install --silent --frozen-lockfile" in calls
    out, calls = build("550.54.15", "auto")
    assert "build 12" in out and "--group gpu-cu12" in calls and "uv pip" not in calls
    out, calls = build("590.1", "12")
    assert "build 12" in out


def test_rclone_on_the_vm_cannot_hang():
    """Each rclone call on the VM has a network timeout, and a growing log does not fail a copy."""
    job = cj.Job("j", "av-j", "L4", "main", remote="aula-drive:aula-voice", root=cj.DRIVE_ROOT, aula_ref=None)
    script = cj.task_script(job, task())
    assert 'rclone "$@" --timeout 2m --contimeout 30s --local-no-check-updated' in script
