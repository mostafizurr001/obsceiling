"""Re-introduce each known failure mode into a COPY of the code and confirm the
test suite catches it. Prints CAUGHT/SURVIVED per mutant; any SURVIVED means the
suite has a blind spot. Run from anywhere: python scripts/mutation_check.py"""
import shutil, subprocess, sys, pathlib, tempfile
SRC = pathlib.Path(__file__).resolve().parents[1]
MUTANTS = [
 ("records: allow unknown onset through to_legacy/onset_view",
  "src/obsceiling/records.py",
  'if fails and a.onset_status == "unknown":\n            raise UnsupportedAnalysis(\n                f"{a.source}/{a.traj_id}: failing run has unknown evidence onset; "',
  'if False and a.onset_status == "unknown":\n            raise UnsupportedAnalysis(\n                f"{a.source}/{a.traj_id}: failing run has unknown evidence onset; "',
  "tests/test_records.py"),
 ("pipeline: not_evaluated G1 silently treated as passed",
  "src/obsceiling/pipeline.py",
  'g["G1"] = GateResult("G1", "not_evaluated", f"E3 {e3.status}: {e3.reason}")',
  'g["G1"] = GateResult("G1", "passed", f"E3 {e3.status}: {e3.reason}")',
  "tests/test_pipeline.py"),
 ("adapter: off-by-one in t_error after dropping prompt",
  "src/obsceiling/adapters/who_and_when.py",
  "t_error = (m - drop) + 1", "t_error = (m - drop)",
  "tests/test_who_and_when.py"),
 ("simulator: reintroduce the unpaired-RNG bug",
  "src/obsceiling/simulate.py",
  "coin = rng.random()\n            if instrumented and coin < faithfulness:",
  "if instrumented and rng.random() < faithfulness:",
  "tests/test_regressions.py"),
 ("pipeline E1: run on unannotated onset instead of refusing",
  "src/obsceiling/pipeline.py",
  "    if unknown:\n        return StageResult(\n            \"E1\", \"not_runnable\",",
  "    if False:\n        return StageResult(\n            \"E1\", \"not_runnable\",",
  "tests/test_pipeline.py"),
 ("pipeline: PROCEED reachable although G4 never evaluated",
  "src/obsceiling/pipeline.py",
  'g["G4"] = GateResult("G4", "not_evaluated", stages["E4"].reason)',
  'g["G4"] = GateResult("G4", "passed", stages["E4"].reason)',
  "tests/test_pipeline.py"),
 ("profile: allow simulated data",
  "src/obsceiling/position_profile.py",
  "if any(a.simulated for a in trajs):", "if False:",
  "tests/test_position_profile.py"),
 ("runio: silently accept unknown fields",
  "src/obsceiling/runio.py",
  "    if extra:\n", "    if False:\n",
  "tests/test_runio.py"),
]
survived = 0
for name, rel, old, new, test in MUTANTS:
    with tempfile.TemporaryDirectory() as td:
        dst = pathlib.Path(td) / 'repo'
        shutil.copytree(SRC, dst, ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache', 'results', 'data', '.venv', 'venv', '.git', '_to_delete', '*.egg-info'))
        f = dst / rel
        s = f.read_text()
        if s.count(old) != 1:
            print(f"?? could not apply ({s.count(old)} matches): {name}"); survived += 1; continue
        f.write_text(s.replace(old, new))
        r = subprocess.run([sys.executable, '-m', 'pytest', test, '-x', '-q', '-p', 'no:cacheprovider'],
                           cwd=dst, capture_output=True, text=True, timeout=300)
        caught = r.returncode != 0
        print(("CAUGHT  " if caught else "SURVIVED") + " | " + name)
        survived += (not caught)
print("survivors:", survived)
