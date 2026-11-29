"""Execution sandboxes. Use DockerSandbox for real runs (no network, CPU and memory caps).
LocalSandbox runs commands directly on your machine and exists only for offline tests."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path


class _Base:
    def __init__(self):
        self.workdir = Path(tempfile.mkdtemp(prefix="tprobe-"))

    def write_files(self, files: dict[str, str]):
        for rel, content in files.items():
            p = self.workdir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)

    def read(self, rel: str) -> str | None:
        p = self.workdir / rel
        return p.read_text(errors="replace") if p.is_file() else None


class LocalSandbox(_Base):
    """UNSAFE: model-written commands run on the host. Tests and oracle runs only."""

    def start(self):
        return self

    def run(self, cmd: str, timeout: int = 30) -> dict:
        try:
            r = subprocess.run(["bash", "-c", cmd], cwd=self.workdir, capture_output=True, text=True,
                               timeout=timeout, env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(self.workdir),
                                                     "GIT_AUTHOR_NAME": "agent", "GIT_AUTHOR_EMAIL": "agent@example.com",
                                                     "GIT_COMMITTER_NAME": "agent", "GIT_COMMITTER_EMAIL": "agent@example.com"})
            return {"exit_code": r.returncode, "output": (r.stdout + r.stderr), "timed_out": False}
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"") + (e.stderr or b"")
            return {"exit_code": 124, "output": out.decode(errors="replace") if isinstance(out, bytes) else str(out),
                    "timed_out": True}

    def close(self):
        shutil.rmtree(self.workdir, ignore_errors=True)


class DockerSandbox(_Base):
    def __init__(self, image: str = "tprobe-sandbox"):
        super().__init__()
        self.image, self.cid = image, None

    def start(self):
        name = f"tprobe-{uuid.uuid4().hex[:10]}"
        r = subprocess.run(["docker", "run", "-d", "--rm", "--name", name, "--network", "none",
                            "--memory", "1g", "--cpus", "1", "--pids-limit", "256",
                            "-v", f"{self.workdir}:/app", "-w", "/app", self.image, "sleep", "infinity"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"docker run failed: {r.stderr.strip()}")
        self.cid = r.stdout.strip()
        return self

    def run(self, cmd: str, timeout: int = 30) -> dict:
        try:
            r = subprocess.run(["docker", "exec", "-w", "/app", self.cid, "timeout", "-k", "2", str(timeout),
                                "bash", "-c", cmd], capture_output=True, text=True, timeout=timeout + 10)
            return {"exit_code": r.returncode, "output": r.stdout + r.stderr, "timed_out": r.returncode == 124}
        except subprocess.TimeoutExpired:
            return {"exit_code": 124, "output": "", "timed_out": True}

    def close(self):
        if self.cid:
            subprocess.run(["docker", "exec", self.cid, "bash", "-c", "rm -rf /app/* /app/.[!.]* 2>/dev/null"],
                           capture_output=True)
            subprocess.run(["docker", "rm", "-f", self.cid], capture_output=True)
        # files created inside the container are root-owned; clean them up from inside first
        shutil.rmtree(self.workdir, ignore_errors=True)


def make_sandbox(backend: str, image: str = "tprobe-sandbox"):
    if backend == "docker":
        return DockerSandbox(image)
    if backend == "local":
        return LocalSandbox()
    raise ValueError(backend)
