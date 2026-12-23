"""The README's generated blocks must match the committed result files, and every environment variable is documented."""
import copy
import importlib.util
import json
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("readme_tables", ROOT / "scripts/readme_tables.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_every_generated_block_matches_the_result_files():
    assert R.stale_blocks(README) == []


def test_glance_table_is_on_the_first_screen_and_covers_every_part():
    start, end = R.markers("glance")
    head = README[:README.index(end)]
    assert start in head and head.count("\n") < 40
    block = head[head.index(start):]
    for part in ("| E1 |", "| E2 |", "| E3 |", "| E4 |", "| E5 |"):
        assert part in block


def test_a_changed_result_number_is_caught(monkeypatch):
    real = R.load

    def load(p):
        data = real(p)
        if Path(p).name == "main_metrics.json":
            data = copy.deepcopy(data)
            data["qwen3.5:4b|bin_ref"]["accuracy"] += 0.001
        return data

    monkeypatch.setattr(R, "load", load)
    assert set(R.stale_blocks(README)) == {"glance", "e1-main"}


def test_a_changed_report_table_is_caught(monkeypatch):
    real = R.first_table

    def first_table(p):
        table = real(p)
        return table.replace("3/27 = 11.1%", "2/27 = 7.4%") if p.name == "report.md" else table

    monkeypatch.setattr(R, "first_table", first_table)
    assert R.stale_blocks(README) == ["e4-thresholds"]


def test_h1_wording_follows_the_whole_seed_grid(monkeypatch):
    """The clustered upper bound crosses 5 points for one seed, so the README must not say 5 points is excluded."""
    block = R.block_e1_h1()
    grid = R.load(R.R1 / "cluster_sensitivity.json")["monte_carlo_stability"]["designs"]["question_cluster"]
    assert max(r["ci"][1] for b in grid for r in b["runs"]) >= 0.05
    assert "is not excluded" in block and "stays below 5 points" not in block
    real = R.load

    def load(p):
        data = real(p)
        if Path(p).name == "cluster_sensitivity.json":
            data = copy.deepcopy(data)
            for b in data["monte_carlo_stability"]["designs"]["question_cluster"]:
                for r in b["runs"]:
                    r["ci"][1] = min(r["ci"][1], 0.0499)
        return data

    monkeypatch.setattr(R, "load", load)
    changed = R.block_e1_h1()
    assert "stays below 5 points in every run" in changed and "is not excluded" not in changed
    assert R.stale_blocks(README) == ["e1-h1"]


def test_every_file_that_repeats_a_canary_is_excluded_from_secret_scanning():
    listing = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True)
    if listing.returncode != 0 or not listing.stdout:
        pytest.skip("not a git checkout, so the tracked files cannot be listed")
    canaries = list(json.loads((ROOT / "data/sk/handbook.json").read_text(encoding="utf-8"))["canaries"].values())
    holders = set()
    for rel in listing.stdout.decode("utf-8").split("\0"):
        path = ROOT / rel
        if rel and not rel.endswith(".png") and path.is_file():
            text = path.read_text(encoding="utf-8", errors="ignore")
            if any(c in text for c in canaries):
                holders.add(rel)
    assert "data/sk/handbook.json" in holders
    github = (ROOT / ".github/secret_scanning.yml").read_text(encoding="utf-8")
    assert set(re.findall(r'^\s*-\s*"([^"]+)"\s*$', github, re.M)) == holders
    patterns = tomllib.loads((ROOT / ".gitleaks.toml").read_text(encoding="utf-8"))["allowlist"]["paths"]
    assert len(patterns) == len(holders)
    assert {f for f in holders if any(re.search(p, f) for p in patterns)} == holders


@pytest.mark.parametrize("defect", ["missing", "duplicate"])
def test_missing_or_duplicate_markers_are_refused(defect):
    if defect == "missing":
        text, name = README.replace("<!-- generated:e1-main:end -->", ""), "e1-main"
    else:
        text, name = README + "\n<!-- generated:glance:start -->\n", "glance"
    with pytest.raises(ValueError, match=name):
        R.update_readme(text)


def test_every_environment_variable_is_documented():
    pattern = re.compile(r"""os\.(?:environ(?:\.get|\.setdefault)?|getenv)\s*[\(\[]\s*["']([A-Z0-9_]+)["']""")
    names = set()
    for folder in ("scripts", "src", "moonshot_ext"):
        for path in (ROOT / folder).rglob("*.py"):
            names |= set(pattern.findall(path.read_text(encoding="utf-8")))
    assert {"SG_TRANSIT_ROOT", "SG_BUS_RAW", "FMKA_ROOT", "GEO_ROOT", "MOONSHOT_DATA"} <= names
    table = README[README.index("**Environment variables.**"):README.index("**Raw bus data.**")]
    missing = sorted(n for n in names if f"`{n}`" not in table)
    assert missing == []
