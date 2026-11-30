"""Execution sandboxes. Use DockerSandbox for real runs (no network, CPU and memory caps).
LocalSandbox runs commands directly on your machine and exists only for offline tests."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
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
            p.write_text(content, newline="\n")

    def read(self, rel: str) -> str | None:
        p = self.workdir / rel
        return p.read_text(errors="replace") if p.is_file() else None


class LocalSandbox(_Base):
    """UNSAFE: model-written commands run on the host. Tests and oracle runs only."""

    _bash: str | None = None
    _bindir: str | None = None

    @classmethod
    def _init_once(cls):
        """Resolve bash path and create python3 shim once per process."""
        if cls._bash is not None:
            return
        cls._bash = shutil.which("bash") or "bash"
        if sys.platform == "win32":
            # Create a python3 wrapper if 'python3' is missing or broken (WindowsApps stub).
            py3 = shutil.which("python3")
            py3_ok = False
            if py3:
                try:
                    py3_ok = subprocess.run([py3, "--version"], capture_output=True, timeout=5).returncode == 0
                except Exception:
                    pass
            if not py3_ok:
                py = shutil.which("python")
                if py:
                    bindir = tempfile.mkdtemp(prefix="tprobe-bin-")
                    wrapper = Path(bindir) / "python3"
                    wrapper.write_text(f'#!/bin/bash\nexec "{py}" "$@"\n')
                    wrapper.chmod(0o755)
                    cls._bindir = bindir

    def start(self):
        self._init_once()
        return self

    def run(self, cmd: str, timeout: int = 30) -> dict:
        try:
            # On Linux, use a minimal env. On Windows, start from the system env
            # (bash needs SYSTEMROOT, COMSPEC, etc.) and only override what we need.
            if sys.platform == "win32":
                env = dict(os.environ)
            else:
                env = {"PATH": "/usr/local/bin:/usr/bin:/bin"}
            env.update({"HOME": str(self.workdir),
                        "GIT_AUTHOR_NAME": "agent", "GIT_AUTHOR_EMAIL": "agent@example.com",
                        "GIT_COMMITTER_NAME": "agent", "GIT_COMMITTER_EMAIL": "agent@example.com"})
            if self._bindir:
                env["PATH"] = self._bindir + os.pathsep + env.get("PATH", "")
            r = subprocess.run([self._bash, "-c", cmd], cwd=self.workdir, capture_output=True, text=True,
                               timeout=timeout, env=env)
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
