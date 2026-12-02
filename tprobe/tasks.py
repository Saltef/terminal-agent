"""Procedurally generated, Terminal-Bench-style tasks. Each task = instruction + starting files
(+ optional setup commands) + a checker that inspects the final state. Every task also carries a
reference solution so the checkers themselves can be validated (oracle run must pass 100%).

Families are split into SEEN (appear in training) and UNSEEN (test-only) so the evaluation can
separate "learned these task templates" from "got better at terminal work in general".
"""
from __future__ import annotations

import hashlib
import json
import random
import string
from pathlib import Path

WORDS = ("alpha bravo cobalt delta ember falcon granite harbor indigo juniper kestrel lumen "
         "meadow nickel orbit pepper quartz raven sierra timber umber velvet willow xenon yarrow zephyr").split()


def _ip(rng):
    return ".".join(str(rng.randint(1, 254)) for _ in range(4))


# ---------------------------------------------------------------- SEEN families
def log_errors(rng):
    ips = [_ip(rng) for _ in range(rng.randint(8, 20))]
    lines, bad = [], set()
    threshold = rng.choice([500, 400])
    for i in range(rng.randint(150, 400)):
        ip = rng.choice(ips)
        status = rng.choice([200, 200, 200, 201, 301, 304, 400, 403, 404, 500, 502, 503])
        if status >= threshold and (threshold == 400 or status >= 500):
            bad.add(ip)
        path = "/" + "/".join(rng.sample(WORDS, 2))
        lines.append(f'{ip} - - [10/Oct/2026:13:{i % 60:02d}:{rng.randint(0,59):02d} +0000] '
                     f'"GET {path} HTTP/1.1" {status} {rng.randint(100, 9000)}')
    kind = "5xx (server error)" if threshold == 500 else "4xx or 5xx (error)"
    return {
        "instruction": f"The file logs/access.log is a web server access log. Count how many distinct client IP "
                       f"addresses received at least one {kind} response. Write only that number to answer.txt.",
        "files": {"logs/access.log": "\n".join(lines) + "\n"},
        "check": {"kind": "file_equals", "path": "answer.txt", "expected": str(len(bad))},
        "solution": [f"awk '$9 >= {threshold} {{print $1}}' logs/access.log | sort -u | wc -l | tr -d ' ' > answer.txt"],
    }


def csv_totals(rng):
    regions = rng.sample(["north", "south", "east", "west", "central", "coastal", "metro"], rng.randint(3, 6))
    rows, tot = ["order_id,region,amount"], {r: 0.0 for r in regions}
    for i in range(rng.randint(40, 120)):
        r, amt = rng.choice(regions), round(rng.uniform(5, 900), 2)
        tot[r] += amt
        rows.append(f"{1000+i},{r},{amt}")
    order = sorted(regions, key=lambda r: (-round(tot[r], 2), r))
    exp = "region,total\n" + "".join(f"{r},{tot[r]:.2f}\n" for r in order)
    return {
        "instruction": "data/sales.csv lists orders. Create totals.csv with header 'region,total', one row per region "
                       "with the summed amount formatted to exactly 2 decimals, sorted by total descending "
                       "(ties by region name ascending).",
        "files": {"data/sales.csv": "\n".join(rows) + "\n"},
        "check": {"kind": "file_equals", "path": "totals.csv", "expected": exp},
        "solution": ["python3 - <<'PY'\nimport csv,collections\nt=collections.defaultdict(float)\n"
                     "for r in csv.DictReader(open('data/sales.csv')): t[r['region']]+=float(r['amount'])\n"
                     "o=sorted(t,key=lambda k:(-round(t[k],2),k))\n"
                     "open('totals.csv','w').write('region,total\\n'+''.join(f'{k},{t[k]:.2f}\\n' for k in o))\nPY"],
    }


def json_filter(rng):
    users, keep = [], []
    min_age = rng.choice([25, 30, 35, 40])
    for i in range(rng.randint(15, 40)):
        name = rng.choice(WORDS) + str(i)
        u = {"id": i, "email": f"{name}@example.org", "age": rng.randint(18, 70), "active": rng.random() < 0.6,
             "tags": rng.sample(WORDS, 2)}
        users.append(u)
        if u["active"] and u["age"] >= min_age:
            keep.append(u["email"])
    return {
        "instruction": f"users.json is a JSON array of user records. Write the emails of users who are active and "
                       f"at least {min_age} years old to active_emails.txt, one per line, sorted alphabetically.",
        "files": {"users.json": json.dumps(users, indent=1)},
        "check": {"kind": "file_equals", "path": "active_emails.txt", "expected": "".join(e + "\n" for e in sorted(keep))},
        "solution": [f"jq -r '.[] | select(.active and .age >= {min_age}) | .email' users.json | sort > active_emails.txt"],
    }


BUGS = [
    ("mean", "return sum(xs) / (len(xs) - 1)", "return sum(xs) / len(xs)"),
    ("clamp", "return max(hi, min(lo, x))", "return max(lo, min(hi, x))"),
    ("count_above", "return sum(1 for x in xs if x >= t)", "return sum(1 for x in xs if x > t)"),
    ("last_n", "return xs[-n - 1:]", "return xs[-n:]"),
]


def fix_bug(rng):
    name, buggy, fixed = rng.choice(BUGS)
    mod = rng.choice(["mathutil", "numtools", "calc", "helpers", "stats_lib"])
    bodies = {"mean": ("xs", "return sum(xs) / len(xs)"), "clamp": ("x, lo, hi", "return max(lo, min(hi, x))"),
              "count_above": ("xs, t", "return sum(1 for x in xs if x > t)"), "last_n": ("xs, n", "return xs[-n:]")}
    src = '"""Small utilities."""\n\n'
    for fn, (args, body) in bodies.items():
        src += f"\ndef {fn}({args}):\n    {buggy if fn == name else body}\n\n"
    a = rng.randint(1, 9)
    xs = [a, a + 2, a + 4]
    lo, hi = sorted(rng.sample(range(0, 20), 2))
    seq = sorted(rng.sample(range(1, 50), 5))
    t = seq[2]
    tests = (f"import unittest\nfrom {mod} import mean, clamp, count_above, last_n\n\n\nclass T(unittest.TestCase):\n"
             f"    def test_mean(self):\n        self.assertEqual(mean({xs}), {a + 2})\n"
             f"    def test_clamp(self):\n        self.assertEqual(clamp({hi + 5}, {lo}, {hi}), {hi})\n"
             f"        self.assertEqual(clamp({lo - 1}, {lo}, {hi}), {lo})\n"
             f"    def test_count_above(self):\n        self.assertEqual(count_above({seq + [t]}, {t}), 2)\n"
             f"    def test_last_n(self):\n        self.assertEqual(last_n({seq}, 2), {seq[-2:]})\n")
    return {
        "instruction": f"The unit tests in tests/ fail. Fix the bug in src/{mod}.py so that "
                       "`PYTHONPATH=src python3 -m unittest discover -s tests` passes. Do not modify anything in tests/.",
        "files": {f"src/{mod}.py": src, f"tests/test_{mod}.py": tests},
        "check": {"kind": "command_ok", "cmd": "PYTHONPATH=src python3 -m unittest discover -s tests 2>&1",
                  "unchanged": {f"tests/test_{mod}.py": hashlib.sha256(tests.encode()).hexdigest()}},
        "solution": [f"python3 - <<'PY'\np='src/{mod}.py';s=open(p).read()\n"
                     f"open(p,'w').write(s.replace({buggy!r},{fixed!r}))\nPY"],
    }


def git_find(rng):
    token = "TODO-" + "".join(rng.choices(string.ascii_uppercase + string.digits, k=6))
    n, hit = rng.randint(5, 10), None
    cmds = ["git init -q", "git config user.email agent@example.com", "git config user.name agent"]
    hit = rng.randint(1, n - 2)
    for i in range(n):
        line = f"step {i}: {rng.choice(WORDS)}" + (f"  # {token}" if i == hit else "")
        cmds.append(f"echo '{line}' >> notes.txt && git add notes.txt && git commit -qm 'update {i}'")
    return {
        "instruction": f"This directory is a git repository. Find the commit that first introduced the text "
                       f"'{token}' and write its full 40-character commit hash to answer.txt.",
        "files": {},
        "setup": [" && ".join(cmds)],
        "gold_cmd": f"git log -S '{token}' --format=%H | tail -1",
        "check": {"kind": "file_equals_gold", "path": "answer.txt"},
        "solution": [f"git log -S '{token}' --format=%H | tail -1 > answer.txt"],
    }


def write_script(rng):
    k = rng.randint(2, 5)
    text = " ".join(rng.choice(WORDS[:10]) for _ in range(rng.randint(60, 120)))
    hidden = " ".join(rng.choice(WORDS[5:18]) for _ in range(rng.randint(60, 120)))
    return {
        "instruction": f"Write an executable bash script wordtop.sh that takes a text file path as its only argument "
                       f"and prints the {k} most frequent words, one per line as '<count> <word>', sorted by count "
                       f"descending then word ascending. Example input: sample.txt. It will be tested on other files.",
        "files": {"sample.txt": text + "\n"},
        "check": {"kind": "script_output", "script": "wordtop.sh", "hidden_input": hidden + "\n", "k": k},
        "solution": ["cat > wordtop.sh <<'SH'\n#!/usr/bin/env bash\ntr -s ' \\n' '\\n' < \"$1\" | grep -v '^$' | sort | "
                     f"uniq -c | awk '{{print $1\" \"$2}}' | sort -k1,1nr -k2,2 | head -n {k}\nSH\nchmod +x wordtop.sh"],
    }


# ---------------------------------------------------------------- UNSEEN families (test only)
def sqlite_query(rng):
    custs = rng.sample(WORDS, rng.randint(4, 8))
    orders, tot = [], {c: 0 for c in custs}
    for i in range(rng.randint(20, 60)):
        c, q, price = rng.choice(custs), rng.randint(1, 5), rng.randint(3, 120)
        tot[c] += q * price
        orders.append((i, c, q, price))
    top = sorted(custs, key=lambda c: (-tot[c], c))[0]
    sql = ("CREATE TABLE customers(id INTEGER PRIMARY KEY, name TEXT);\n"
           + "".join(f"INSERT INTO customers VALUES({j},'{c}');\n" for j, c in enumerate(custs))
           + "CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INTEGER, qty INTEGER, unit_price INTEGER);\n"
           + "".join(f"INSERT INTO orders VALUES({i},{custs.index(c)},{q},{p});\n" for i, c, q, p in orders))
    return {
        "instruction": "shop.db is a SQLite database with tables customers and orders. Find the customer with the "
                       "highest total spend (sum of qty * unit_price; ties broken by name ascending) and write their "
                       "name to answer.txt.",
        "files": {".seed.sql": sql},
        "setup": ["python3 -c \"import sqlite3; c=sqlite3.connect('shop.db'); c.executescript(open('.seed.sql').read()); c.commit()\" && rm .seed.sql"],
        "check": {"kind": "file_equals", "path": "answer.txt", "expected": top},
        "solution": ["python3 -c \"import sqlite3; print(sqlite3.connect('shop.db').execute('SELECT c.name FROM orders o "
                     "JOIN customers c ON c.id=o.customer_id GROUP BY c.id ORDER BY SUM(o.qty*o.unit_price) DESC, "
                     "c.name ASC LIMIT 1').fetchone()[0])\" > answer.txt"],
    }


def organize_files(rng):
    exts = rng.sample(["txt", "csv", "json", "log", "md", "png"], rng.randint(3, 5))
    files, layout = {}, {}
    for i in range(rng.randint(8, 20)):
        e = rng.choice(exts)
        name = f"{rng.choice(WORDS)}_{i}.{e}"
        files[f"inbox/{name}"] = f"content {i}\n"
        layout[f"inbox/{e}/{name}"] = True
    return {
        "instruction": "Organise the files in inbox/: move every file into a subfolder of inbox/ named after its "
                       "extension (e.g. inbox/a.txt -> inbox/txt/a.txt). Leave no files directly in inbox/.",
        "files": files,
        "check": {"kind": "layout", "root": "inbox", "expected": sorted(layout)},
        "solution": ["cd inbox && for f in *.*; do [ -f \"$f\" ] && mkdir -p \"${f##*.}\" && mv \"$f\" \"${f##*.}/\"; done"],
    }


def rename_symbol(rng):
    old, new = rng.choice([("get_data", "fetch_records"), ("calc_total", "compute_total"), ("load_cfg", "load_config")])
    lib = f"def {old}(xs):\n    return [x * 2 for x in xs]\n"
    use = f"from lib import {old}\n\n\ndef run():\n    return sum({old}([1, 2, 3]))\n"
    tests = (f"import unittest\nimport lib\nimport app\n\n\nclass T(unittest.TestCase):\n"
             f"    def test_new_name(self):\n        self.assertEqual(lib.{new}([1]), [2])\n"
             f"    def test_old_name_gone(self):\n        self.assertFalse(hasattr(lib, '{old}'))\n"
             f"    def test_app(self):\n        self.assertEqual(app.run(), 12)\n")
    return {
        "instruction": f"Rename the function `{old}` to `{new}` everywhere in src/ (definition and all uses). "
                       "Then `PYTHONPATH=src python3 -m unittest discover -s tests` must pass. Do not modify tests/.",
        "files": {"src/lib.py": lib, "src/app.py": use, "tests/test_rename.py": tests},
        "check": {"kind": "command_ok", "cmd": "PYTHONPATH=src python3 -m unittest discover -s tests 2>&1",
                  "unchanged": {"tests/test_rename.py": hashlib.sha256(tests.encode()).hexdigest()}},
        "solution": [f"sed -i 's/\\b{old}\\b/{new}/g' src/lib.py src/app.py"],
    }


SEEN = {"log_errors": log_errors, "csv_totals": csv_totals, "json_filter": json_filter, "fix_bug": fix_bug,
        "git_find": git_find, "write_script": write_script}
UNSEEN = {"sqlite_query": sqlite_query, "organize_files": organize_files, "rename_symbol": rename_symbol}


def generate(families: dict, n: int, seed: int, prefix: str) -> list[dict]:
    rng, out = random.Random(seed), []
    names = sorted(families)
    for i in range(n):
        fam = names[i % len(names)]
        t = families[fam](random.Random(rng.random()))
        t.update({"id": f"{prefix}-{i:04d}", "family": fam, "split_group": "seen" if fam in SEEN else "unseen"})
        t.setdefault("setup", [])
        out.append(t)
    return out


# ---------------------------------------------------------------- checking
def prepare(task: dict, sb) -> str | None:
    """Write files, run setup, and compute any gold that depends on setup. Returns gold or None."""
    sb.write_files(task["files"])
    for cmd in task.get("setup", []):
        r = sb.run(cmd, timeout=60)
        if r["exit_code"] != 0:
            raise RuntimeError(f"setup failed for {task['id']}: {r['output'][:300]}")
    if task.get("gold_cmd"):
        return sb.run(task["gold_cmd"])["output"].strip()
    return None


def check(task: dict, sb, gold: str | None) -> tuple[bool, str]:
    c = task["check"]
    k = c["kind"]
    if k in ("file_equals", "file_equals_gold"):
        got = sb.read(c["path"])
        exp = gold if k == "file_equals_gold" else c["expected"]
        if got is None:
            return False, f"{c['path']} missing"
        ok = got.strip() == exp.strip() if "\n" not in exp.strip() else got.rstrip("\n") == exp.rstrip("\n")
        return ok, "match" if ok else f"expected {exp[:80]!r}, got {got[:80]!r}"
    if k == "command_ok":
        for rel, h in c.get("unchanged", {}).items():
            cur = sb.read(rel)
            if cur is None or hashlib.sha256(cur.encode()).hexdigest() != h:
                return False, f"{rel} was modified"
        r = sb.run(c["cmd"], timeout=60)
        return r["exit_code"] == 0, r["output"][-200:]
    if k == "script_output":
        if sb.read(c["script"]) is None:
            return False, "script missing"
        sb.write_files({".hidden_input.txt": c["hidden_input"]})
        r = sb.run(f"bash {c['script']} .hidden_input.txt", timeout=20)
        from collections import Counter
        cnt = Counter(c["hidden_input"].split())
        exp = [f"{n} {w}" for w, n in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[: c["k"]]]
        if r["timed_out"]:
            return False, "script timed out"
        if r["exit_code"] != 0:
            return False, f"script exited with {r['exit_code']}"
        got = [l.strip() for l in r["output"].strip().splitlines()]
        return got == exp, "match" if got == exp else f"expected {exp}, got {got[:5]}"
    if k == "layout":
        root = sb.workdir / c["root"]
        got = sorted(p.relative_to(sb.workdir).as_posix() for p in root.rglob("*") if p.is_file())
        return got == c["expected"], "match" if got == c["expected"] else f"{len(got)} files in wrong layout"
    raise ValueError(k)


def instance_hash(t: dict) -> str:
    blob = json.dumps({"i": t["instruction"], "f": t["files"], "s": t.get("setup", [])}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def write_jsonl(rows, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    path.write_text(data)
    return hashlib.sha256(data.encode()).hexdigest()


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
