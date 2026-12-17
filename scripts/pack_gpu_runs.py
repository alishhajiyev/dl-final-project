"""Pack the GPU training results from the server into gpu_runs.zip , started on the server from the repository root.


It takes runs/<run>/ and checkpoints/<run>/best.pt for every GPU run, plus runs/compare_val/.
The archive leaves out last.pt, smoke tests, memory tests and logs, because they are not tracked in Git.
"""
import zipfile
from pathlib import Path

PREFIXES = ("dpg_", "ppo_")
out = Path("gpu_runs.zip")
n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for d in sorted(Path("runs").iterdir()):
        if d.is_dir() and (d.name.startswith(PREFIXES) or d.name == "compare_val"):
            for f in d.rglob("*"):
                if f.is_file():
                    z.write(f)
                    n += 1
    for f in sorted(Path("checkpoints").glob("*/best.pt")):
        if f.parent.name.startswith(PREFIXES):
            z.write(f)
            n += 1
print(f"{out}: {n} files, {out.stat().st_size / 2**20:.1f} MB")
