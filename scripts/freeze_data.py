"""Record the sha256 of the downloaded data files in configs/final.yaml ; it was run once, before the test evaluation."""
import json
import re

from src.config import DATA_RAW, ROOT

manifest = json.loads((DATA_RAW / "MANIFEST.json").read_text())
line = "data_sha256: {" + ", ".join(f"'{k}': '{v['sha256']}'" for k, v in sorted(manifest.items())) + "}"
path = ROOT / "configs" / "final.yaml"
path.write_text(re.sub(r"^data_sha256:.*$", line, path.read_text(encoding="utf-8"), flags=re.M), encoding="utf-8")
print(line)
