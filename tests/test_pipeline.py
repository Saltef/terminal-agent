"""Offline end-to-end test with the LOCAL backend and scripted policies (no model, no Docker).
Checks: every checker passes on the reference solution and fails on an empty attempt."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tprobe.agent import classify_action, parse_action, run_episode  # noqa: E402
from tprobe.grade import paired_compare, wilson  # noqa: E402
from tprobe.sandbox import LocalSandbox  # noqa: E402
from tprobe.tasks import SEEN, check, generate, prepare, read_jsonl  # noqa: E402


class Null:
    usage = {}

    def chat(self, m, temperature=None):
        return '{"tool": "finish", "args": {}}'


def sh(*args):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_units():
    assert parse_action('ok {"tool": "bash", "args": {"command": "ls"}}') == ("bash", {"command": "ls"})
    assert parse_action("```json\n{\"tool\":\"finish\",\"args\":{}}\n```")[0] == "finish"
    assert parse_action("nothing") is None
    # the parser is permissive; classify_action reports how far each reply is from the stated protocol
    assert classify_action('{"tool": "bash", "args": {"command": "ls"}}') == "strict"
    assert classify_action('```json\n{"tool":"finish","args":{}}\n```') == "code_fence"
    assert classify_action('Let me look.\n{"tool": "bash", "args": {"command": "ls"}}\nThen read it.') == "extra_text"
    assert classify_action('{"tool": "bash", "args": {"command": "ls"}} {"tool": "finish", "args": {}}') == "multiple_objects"
    assert classify_action('{"tool": "bash", "args": {}}') == "bad_args"
    assert classify_action('{"tool": "bash", "args": "ls"}') == "bad_args"
    assert classify_action("I will run ls") == "no_json"
    assert classify_action('{"tool": "bash", "args": {"command": "ls"') == "invalid_json"
    assert classify_action('{"command": "ls"}') == "missing_tool"
    assert classify_action('{"tool": "python", "args": {}}') == "unsupported_tool"
    lo, hi = wilson(50, 100)
    assert 0.39 < lo < 0.41 and 0.59 < hi < 0.61
    a = [{"id": str(i), "passed": i < 30} for i in range(100)]
    b = [{"id": str(i), "passed": i < 50} for i in range(100)]
    r = paired_compare(a, b)
    assert abs(r["delta"] - 0.2) < 1e-9 and r["delta_ci95"][0] > 0 and r["mcnemar_p"] < 0.001
    # family-cluster bootstrap: a gain confined to one of 3 families is not robust to resampling families
    fa = [{"id": str(i), "family": "f%d" % (i % 3), "passed": False} for i in range(60)]
    fb = [{"id": str(i), "family": "f%d" % (i % 3), "passed": i % 3 == 0} for i in range(60)]
    r = paired_compare(fa, fb)
    assert r["delta_ci95"][0] > 0 and r["n_families"] == 3 and r["delta_ci95_family"][0] == 0.0
    # paired comparison refuses mismatched or duplicated task ids unless partial is explicit
    for bad in (fb[:-1], fb + fb[:1]):
        try:
            paired_compare(fa, bad)
            raise AssertionError("mismatched ids accepted")
        except ValueError:
            pass
    assert paired_compare(fa, fb[:-1], allow_partial=True)["excluded_only_a"] == 1


def test_script_checker_requires_clean_exit():
    t = next(t for t in generate(SEEN, 12, 0, "x") if t["check"]["kind"] == "script_output")
    for suffix, want in (("", True), ("; exit 1", False)):
        sb = LocalSandbox().start()
        try:
            gold = prepare(t, sb)
            for cmd in t["solution"]:
                sb.run(cmd)
            if suffix:
                script = t["check"]["script"]
                sb.write_files({script: sb.read(script).rstrip("\n") + suffix + "\n"})
            assert check(t, sb, gold)[0] is want, (suffix, check(t, sb, gold))
        finally:
            sb.close()


def test_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        sh("scripts/01_build_tasks.py", "--out-dir", str(td), "--n-train", "24", "--n-test-seen", "18",
           "--n-test-unseen", "9")
        test = read_jsonl(td / "test.jsonl")
        assert {t["split_group"] for t in test} == {"seen", "unseen"}
        out = sh("scripts/02_run_eval.py", "--client", "oracle", "--name", "_t_oracle", "--backend", "local",
                 "--tasks", str(td / "test.jsonl"))
        assert "pass 100.0%" in out, out
        nulls = [run_episode(Null(), LocalSandbox(), t) for t in test]
        assert sum(r["passed"] for r in nulls) == 0, "a checker passes without any work"
        out = sh("scripts/03_collect_teacher.py", "--client", "oracle", "--backend", "local", "--samples", "1",
                 "--tasks", str(td / "train.jsonl"), "--out", str(td / "sft.jsonl"))
        assert json.loads(out)["kept"] == 24, out
        out = sh("scripts/02_run_eval.py", "--client", "oracle", "--name", "_t_fewshot", "--backend", "local",
                 "--tasks", str(td / "test.jsonl"), "--fewshot", str(td / "sft.jsonl"), "--k", "2")
        assert "pass 100.0%" in out, out
        out = sh("scripts/05_compare.py", "runs/_t_oracle", "runs/_t_fewshot")
        assert "NO CLEAR DIFFERENCE" in out, out
    for n in ("_t_oracle", "_t_fewshot"):
        shutil.rmtree(ROOT / "runs" / n, ignore_errors=True)


if __name__ == "__main__":
    test_units()
    test_script_checker_requires_clean_exit()
    test_end_to_end()
    print("all tests passed")
