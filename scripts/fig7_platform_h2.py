# -*- coding: utf-8 -*-
"""Heritability through the platform's own tool, on the packages Fig. 7 uses."""
from _env import platform_root  # noqa: E402
import os, shutil, subprocess, sys
from pathlib import Path

PROJ = Path(str(Path(__file__).resolve().parents[1]))
REL = Path(str(platform_root() / "releases/20261128-78e705de/release"))
SRV = Path(str(platform_root() / "app/20261202-report-file-descriptions/server"))
PY = sys.executable
WORK = PROJ / "work/fig7_platform"

sys.path.insert(0, str(SRV))
import tool_runner                                     # noqa: E402


def _stage(src, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for f in Path(src).iterdir():
        target = dest / f.name
        if target.exists():
            continue
        try:
            os.link(f, target)
        except OSError:
            shutil.copy(f, target)
    return dest


def run(panel, columns, min_n=None):
    run_dir = WORK / "h2" / panel
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    pkg = _stage(WORK / panel / "train", run_dir / "inputs" / "package")
    fields = {"columns": ";".join(columns)}
    if min_n:
        fields["min_n"] = min_n
    plan = tool_runner.plan("heritability", fields, {"package": str(pkg)}, run_dir, REL, PROJ, PY)
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    log = run_dir / "run.log"
    with log.open("w", encoding="utf-8") as fh:
        for i, step in enumerate(plan.steps, 1):
            fh.write("Step %d/%d: %s\n" % (i, len(plan.steps), Path(step.argv[1]).name)); fh.flush()
            cp = subprocess.run([str(a) for a in step.argv], cwd=str(plan.cwd or run_dir),
                                env=env, stdout=fh, stderr=subprocess.STDOUT)
            if cp.returncode not in step.ok_codes:
                raise RuntimeError("step failed %d, see %s" % (cp.returncode, log))
    tsv = Path(plan.outputs["h2_table.tsv"])
    out = WORK / ("%s_h2.tsv" % panel)
    shutil.copy(tsv, out)
    print("== %s -> %s" % (panel, out))
    print(tsv.read_text())


if __name__ == "__main__":
    run("d1", ["grain_yield|BLUE|B2I", "grain_yield|BLUE|B5I",
               "grain_yield|BLUE|MEL", "grain_yield|BLUE|LHT"]) if os.environ.get("H2_BOTH") else None
    run("d2", ["Grain_area_mm2|BLUE|OMSK_2021", "Gluten_content_pct|BLUE|OMSK_2022",
               "Grain_perimeter_mm|BLUE|OMSK_2021", "Days_to_maturity|BLUE|KARABALYK_2020",
               "Days_heading-maturity|BLUE|OMSK_2020"], min_n=100)
    print("ALL DONE")
