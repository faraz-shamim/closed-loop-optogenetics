"""Embed paper/manuscript.md, paper/supplement.md and paper/claims.csv into kernels_src/r1_render.py (orchestration only)."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
docs = {n: (ROOT / "paper" / n).read_text(encoding="utf-8") for n in ("manuscript.md", "supplement.md", "claims.csv")}
tpl = (ROOT / "kernels" / "r1_render_template.py").read_text(encoding="utf-8")
(ROOT / "kernels" / "r1_render.py").write_text(tpl.replace("__DOCS__", repr(json.dumps(docs))), encoding="utf-8")
print("embedded", {k: len(v) for k, v in docs.items()})
