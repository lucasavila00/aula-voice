"""The Colab job script, with a fake `colab` (no session is made)."""

import importlib.util
import json
import subprocess
from pathlib import Path

import sys
import time

import pytest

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
        self.balance, self.rate, self.count = balance, 0.08, 1
        self.polls = 0
        self.live = set()
        self.drive_bytes = 1e9
        self.mounted = mounted
        self.calls = []

    def __call__(self, argv, stdin, timeout, stream):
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
            self.rate += 5.0 if "--gpu" in args else 0.08
            self.count += 1
            return cj.Result(0, "created")
        if command == "stop":
            self.live.discard(args[2])
            self.balance -= 2.5
            self.rate, self.count = 0.08, 1
            return cj.Result(0, "stopped")
        if command == "drivemount":
            return cj.Result(0, "" if self.mounted else "Please visit:\n\nhttps://example.test/consent\n")
        if command == "ssh":
            if stdin.startswith("du -sb"):
                return cj.Result(0, f"{int(self.drive_bytes)}\n")
            if stdin.startswith("test -d"):
                return cj.Result(0 if self.mounted else 1, "mounted\n" if self.mounted else "")
            if stdin.startswith("cat ") and "setup.code" in stdin:  # a poll of the detached setup
                self.polls += 1
                return cj.Result(0, "0\n---\nbuild 13\n" if self.polls > 1 else "---\nResolved\n")
            if stdin.startswith("cat ") and "setup.log" in stdin:
                return cj.Result(0, f"commit {SHA}\ndriver 580.1\nbuild 13\n")
            return cj.Result(0, "started pid 42\n")
        if command == "exec":
            return cj.Result(1, "holding the kernel", "Timeout waiting for output")
        if command == "download":
            Path(args[-1]).write_text("x")
            return cj.Result(0, "")
        raise AssertionError(args)


def harness(tmp_path, **kwargs):
    fake = FakeColab(**kwargs)
    lines = []
    h = cj.Harness(cj.Colab(tmp_path, runner=fake), cj.Registry(tmp_path), out=lines.append, sleep=lambda s: None)
    return h, fake, lines


def test_parse_usage():
    usage = cj.parse_usage(USAGE.format(239.98, 0.08, 1))
    assert (usage.balance, usage.rate, usage.assignments) == (239.98, 0.08, 1)
    with pytest.raises(ValueError):
        cj.parse_usage("error")


def test_drive_auth_url():
    assert cj.drive_auth_url("[colab] REQUIRED\nPlease visit:\n\nhttps://x.test/a?b=1\n") == "https://x.test/a?b=1"
    assert cj.drive_auth_url("Mounted at /content/drive") is None


def test_start_and_stop(tmp_path):
    h, fake, _ = harness(tmp_path)
    h.start("data-1", "L4", "step-2-data", "echo hi")
    commands = [args[0] for args, _ in fake.calls]
    # mount check, Drive size, setup start, two polls, setup log, Drive size, launch
    assert commands == ["usage", "new", "usage", "drivemount"] + ["ssh"] * 8 + ["exec"]
    new = fake.calls[1][0]
    assert new == ["new", "-s", "av-data-1", "--gpu", "L4"]
    job = h.registry.get("data-1")
    assert job.session_rate == 5.0 and job.commit == SHA and job.commands[0]["command"] == "echo hi"
    # The isolated state file of the CLI.
    assert h.colab.calls[0][2] == str(tmp_path / "cli-sessions.json")
    row = h.stop("data-1")
    assert row["balance_delta"] == 2.5 and row["session_rate"] == 5.0 and row["commit"] == SHA
    events = [json.loads(line)["event"] for line in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert events == ["new", "setup", "launch", "stop"]
    with pytest.raises(SystemExit):
        h.stop("data-1")


def test_never_touches_other_sessions(tmp_path):
    h, fake, _ = harness(tmp_path)
    for action in (h.stop, h.status, h.mount):
        with pytest.raises(SystemExit):
            action("m-s-use4a7-2tk1r8yr93pbd")
    assert fake.calls == []


def test_job_names(tmp_path):
    h, _, _ = harness(tmp_path)
    for bad in ("Data", "a b", "x;rm", "-x"):
        with pytest.raises(SystemExit):
            h.new(bad, None, "main")
    h.new("cpu-test", None, "main")
    with pytest.raises(SystemExit, match="runs in"):
        h.new("cpu-test", None, "main")


def test_drive_not_granted_stops_before_setup(tmp_path):
    h, fake, lines = harness(tmp_path, mounted=False)
    with pytest.raises(SystemExit):
        h.start("t", None, "main", "echo hi")
    assert not any("setup" in (stdin or "") for _, stdin in fake.calls)
    assert any("https://example.test/consent" in line for line in lines)
    assert h.registry.get("t").stopped_at is None  # still registered, so `stop t` works


def test_scripts_are_valid_bash(tmp_path):
    job = cj.Job("j", "av-j", "A100", "main", commands=[])
    for script in (
        cj.setup_script(job, "main"),
        cj.setup_script(job, None),
        cj.launch_script(job, "echo 'quoted' \"$AULA_ROOT\" && false", 1),
        cj.job_script(job, "echo hi", 1),
        cj.status_script(job, 20),
    ):
        path = tmp_path / "s.sh"
        path.write_text(script)
        assert subprocess.run(["bash", "-n", str(path)]).returncode == 0
    compile(cj.hold_code(job), "hold", "exec")


def test_job_script_runs_detached_and_records_exit(tmp_path, monkeypatch):
    """The job script on this machine, with the VM paths moved into tmp_path."""
    monkeypatch.setattr(cj, "VM_JOBS", str(tmp_path / "jobs"))
    monkeypatch.setattr(cj, "VM_REPO", str(tmp_path))
    job = cj.Job("j", "av-j", None, "main", root=str(tmp_path / "drive"))
    (tmp_path / "jobs" / "j").mkdir(parents=True)
    script = tmp_path / "job.sh"
    script.write_text(cj.job_script(job, 'echo "root=$AULA_ROOT job=$JOB nosync=$UV_NO_SYNC"; exit 7', 1))
    subprocess.run(["bash", str(script)], check=True, timeout=30)
    log = (tmp_path / "jobs" / "j" / "log.txt").read_text()
    assert f"root={tmp_path / 'drive'} job=j nosync=1" in log
    assert (tmp_path / "jobs" / "j" / "exit_code").read_text().strip() == "7"
    assert (tmp_path / "drive" / "jobs" / "j" / "log.txt").read_text() == log


def test_cuda_switch(tmp_path, monkeypatch):
    """The setup script picks the CPU group, CUDA 13 or CUDA 12 from the driver."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls"
    for name in ("uv", "git"):
        (bin_dir / name).write_text(f'#!/bin/bash\necho "{name} $*" >>{log}\n')
        (bin_dir / name).chmod(0o755)
    monkeypatch.setattr(cj, "DRIVE", str(tmp_path / "drive"))
    monkeypatch.setattr(cj, "VM_REPO", str(tmp_path / "repo"))
    monkeypatch.setattr(cj, "VM_JOBS", str(tmp_path / "jobs"))
    (tmp_path / "drive" / "MyDrive").mkdir(parents=True)
    (tmp_path / "repo" / ".git").mkdir(parents=True)

    def build(driver, mode):
        smi = bin_dir / "nvidia-smi"
        # No driver: an nvidia-smi that prints nothing (this machine has a real one on the PATH).
        smi.write_text(f"#!/bin/bash\necho {driver or ''}\n")
        smi.chmod(0o755)
        log.write_text("")
        job = cj.Job("j", "av-j", "A100", "main", cuda=mode, root=str(tmp_path / "drive" / "MyDrive" / "av"))
        out = subprocess.run(
            ["bash", "-c", cj.setup_script(job, None)],
            capture_output=True,
            text=True,
            env={"PATH": f"{bin_dir}:/usr/bin:/bin"},
        )
        assert out.returncode == 0, out.stderr
        return out.stdout, log.read_text()

    out, calls = build(None, "auto")
    assert "build cpu" in out and "--group cpu" in calls
    out, calls = build("580.65.06", "auto")
    assert "build 13" in out and "--group gpu" in calls and "cu128" not in calls
    out, calls = build("550.54.15", "auto")
    assert "build 12" in out and cj.CUDA12_TORCH_INDEX in calls and "onnxruntime-gpu" in calls
    out, calls = build("590.1", "12")
    assert "build 12" in out


def test_balance_floor_and_gpu_rule(tmp_path):
    h, fake, lines = harness(tmp_path, balance=99.5)
    with pytest.raises(SystemExit, match="below the floor"):
        h.new("low", "L4", "main")
    assert [args[0] for args, _ in fake.calls] == ["usage"] and "low" not in h.registry.load()
    assert any("balance before: 99.5" in line for line in lines)
    h, fake, _ = harness(tmp_path / "b")
    with pytest.raises(SystemExit, match="owner's go"):
        h.new("big", "A100", "main")
    assert fake.calls == []
    h.new("big", "A100", "main", owner_go=True)
    h.new("cpu", None, "main")


def test_setup_failure_stops(tmp_path):
    h, fake, _ = harness(tmp_path)
    h.new("j", "L4", "main")
    real = fake.__call__

    def failing(argv, stdin, timeout, stream):
        if stdin and stdin.startswith("cat ") and "setup.code" in stdin:
            return cj.Result(0, "3\n---\nGoogle Drive is not mounted\n")
        return real(argv, stdin, timeout, stream)

    h.colab.runner = failing
    with pytest.raises(SystemExit, match="exit 3"):
        h.setup("j")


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


def test_lost_session_and_resume(tmp_path):
    h, fake, lines = harness(tmp_path)
    h.start("run0", "L4", "main", "bash run0.sh")
    fake.live.clear()  # Colab stopped the session
    h.status("run0")
    job = h.registry.get("run0")
    assert job.stopped_at and any("is gone" in line for line in lines)
    events = [json.loads(line)["event"] for line in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert events[-1] == "lost"
    h.start("run0", "L4", "main", "bash run0.sh")
    job = h.registry.get("run0")
    assert job.session == "av-run0-2" and job.stopped_at is None and job.root == cj.DEFAULT_ROOT
    assert job.sessions[0]["session"] == "av-run0" and job.sessions[0]["commands"][0]["command"] == "bash run0.sh"
    h.stop("run0")
    h.start("run0", "L4", "main", "bash run0.sh")  # after a stop too
    assert h.registry.get("run0").session == "av-run0-3"


def test_drive_size_limit(tmp_path):
    h, fake, lines = harness(tmp_path)
    fake.drive_bytes = 45e9
    h.start("a", "L4", "main", "echo hi")
    assert any("WARNING" in line for line in lines)
    fake.drive_bytes = 51e9
    with pytest.raises(SystemExit, match="above the limit"):
        h.start("b", "L4", "main", "echo hi")
    assert h.registry.get("b").stopped_at  # its session was stopped at once
    with pytest.raises(SystemExit, match="no session is made"):
        h.new("c", "L4", "main")  # the last known size is above the limit


def test_mount_waits_for_the_click_then_retries(tmp_path):
    h, fake, lines = harness(tmp_path, mounted=False)
    h.new("m", None, "main")
    real = fake.__call__

    tries = []

    def granted_after_first(argv, stdin, timeout, stream):
        if argv[3] == "drivemount":
            tries.append(1)
            if len(tries) == 1:  # the consent URL; the person clicks Allow while we wait
                return cj.Result(0, "Please visit:\n\nhttps://example.test/consent\n")
            fake.mounted = True
        return real(argv, stdin, timeout, stream)

    fake.mounted = False
    h.colab.runner = granted_after_first
    assert h.mount("m", consent_wait=10)
    assert any("one click" in line for line in lines) and len(tries) == 2
