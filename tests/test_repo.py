"""Manifests, skill text and example files stay in step with the code."""
import json
import os
import re
from pathlib import Path

import pytest

import supersolver as s

ROOT = Path(__file__).resolve().parent.parent
SKILL = (ROOT / "skills/solve/SKILL.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("path", sorted((ROOT / "examples").glob("*.json")), ids=lambda p: p.stem)
def test_example_files(path, monkeypatch):
    monkeypatch.chdir(ROOT)
    spec = json.loads(path.read_text(encoding="utf-8"))
    r = s.solve(spec, time_limit=min(12, spec.get("time_limit", 12))).to_dict()
    assert r["status"] in ("exact", "optimal", "feasible", "estimate")
    if path.stem == "job_shop":
        assert r["objective"] == 55


def test_manifests():
    plugin = json.loads((ROOT / ".claude-plugin/plugin.json").read_text(encoding="utf-8"))
    market = json.loads((ROOT / ".claude-plugin/marketplace.json").read_text(encoding="utf-8"))
    assert market["plugins"][0]["name"] == plugin["name"] == "supersolver"
    assert plugin["version"] == s.__version__


def test_skill_header_and_links():
    head = SKILL.split("---")[1]
    listing = sum(len(re.search(rf"^{k}: (.*)$", head, re.M).group(1)) for k in ("description", "when_to_use"))
    assert listing <= 1536
    for link in re.findall(r"\]\((references/[^)]+)\)", SKILL):
        assert (ROOT / "skills/solve" / link).is_file()


def test_docs_mention_only_real_types():
    s.load_all()
    named = set()
    for page in ("routing", "industrial", "computing", "electrical"):
        text = (ROOT / f"skills/solve/references/{page}.md").read_text(encoding="utf-8")
        cells = {c for line in text.split("## Disguises")[0].splitlines() if line.startswith("| ") for c in re.findall(r"`([a-z0-9_]+)`", line.split("|")[2])}
        chains = {c for line in text.split("## Chains across fields")[-1].split("\nOptimizing")[0].splitlines() if page == "routing" and line.startswith("| ") for c in re.findall(r"[a-z]+(?:_[a-z]+)+", line.split("|")[2])}
        assert cells and (cells | chains) - {"conflicts", "requires", "max_evals"} <= set(s.REGISTRY), page
        named |= cells
    assert not set(s.REGISTRY) - named - {"lp"}, "types that no page mentions"
    for readme in ("README.md", "README.tr.md"):
        text = (ROOT / readme).read_text(encoding="utf-8")
        assert not [t for t in s.REGISTRY if f"`{t}`" not in text], readme


def test_catalog_and_find(capsys):
    from supersolver.cli import main

    assert main(["catalog"]) == 0 and len(capsys.readouterr().out) < 2600  # stays cheap to read
    assert main(["catalog", "electrical"]) == 0 and "power_flow" in capsys.readouterr().out
    assert main(["catalog", "cooking"]) == 2
    for words, wanted in (("control chart", "control_chart"), ("waiting line servers", "queue"), ("resistor", "component_values"), ("shift plan employees", "roster"), ("net present value investment", "cash_flow"), ("reserved instances cloud", "cloud_commitment")):
        assert wanted in list(s.find(words))[:3], (words, list(s.find(words)))


def test_works_without_speed_packages(tmp_path):
    import subprocess
    import sys

    code = ("import numpy as np, supersolver as s; from supersolver import fast, routing; assert not fast.AVAILABLE and not routing.has_pyvrp(); xy = (np.random.default_rng(0).random((30, 2)) * 100).tolist();"
            "a = s.solve({'type': 'tsp', 'coords': xy}, time_limit=8); b = s.solve({'type': 'vrp', 'coords': xy[:14], 'demands': [0] + [1] * 13, 'capacity': 5, 'vehicles': 3}, time_limit=4);"
            "assert a.solution and b.solution and a.verification['passed'] and b.verification['passed'], (a, b)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "SUPERSOLVER_NO_SPEED": "1"}, capture_output=True, encoding="utf-8")
    assert out.returncode == 0, out.stderr[-1500:]


def test_launcher_from_another_folder(tmp_path):
    import subprocess
    import sys

    (tmp_path / "p.json").write_text(json.dumps({"type": "math", "expression": "2^10"}), encoding="utf-8")
    env = {**os.environ, "SUPERSOLVER_PYTHON": sys.executable}
    out = subprocess.run([sys.executable, str(ROOT / "scripts/ss.py"), "solve", "p.json"], cwd=tmp_path, env=env, capture_output=True, encoding="utf-8")
    assert out.returncode == 0 and json.loads(out.stdout)["objective"] == 1024
