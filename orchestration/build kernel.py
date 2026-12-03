"""Assemble one self-contained private Kaggle script kernel (orchestration only).

Usage: python build_kernel.py <slug> <title> <main.py> [--sources a,b] [--internet]
The optoalloc package sources are embedded verbatim and written to
/kaggle/working/src at run time, so each saved kernel version is a complete,
hash-identified record of the code that produced its outputs.  No numerical
code is executed locally.
"""
import argparse
import os
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "optoalloc"
OWNER = os.environ.get("KAGGLE_OWNER", "your-kaggle-username")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("title")
    ap.add_argument("main")
    ap.add_argument("--sources", default="")
    ap.add_argument("--internet", action="store_true")
    a = ap.parse_args()
    files = {p.name: p.read_text(encoding="utf-8") for p in sorted(PKG.glob("*.py"))}
    main_src = (ROOT / "kernels" / a.main).read_text(encoding="utf-8")
    pkg_hash = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    main_hash = hashlib.sha256(main_src.encode()).hexdigest()
    header = (
        "# AUTO-ASSEMBLED PRIVATE KAGGLE KERNEL - Optogenetics allocation study\n"
        f"# kernel: {a.slug}\n# package_sha256: {pkg_hash}\n# main_sha256: {main_hash}\n"
        "import json, os, sys, hashlib\n"
        f"_FILES = json.loads({json.dumps(json.dumps(files))})\n"
        "_SRC = '/kaggle/working/src/optoalloc'\n"
        "os.makedirs(_SRC, exist_ok=True)\n"
        "for _n, _s in _FILES.items():\n"
        "    open(os.path.join(_SRC, _n), 'w', encoding='utf-8').write(_s)\n"
        "sys.path.insert(0, '/kaggle/working/src')\n"
        f"KERNEL_SLUG = {a.slug!r}\nPACKAGE_SHA256 = {pkg_hash!r}\nMAIN_SHA256 = {main_hash!r}\n"
        "# - main\n")
    out = ROOT / "build" / a.slug
    out.mkdir(parents=True, exist_ok=True)
    (out / "script.py").write_text(header + main_src, encoding="utf-8")
    meta = {"id": f"{OWNER}/{a.slug}", "title": a.title, "code_file": "script.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False,
            "enable_internet": bool(a.internet), "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [s for s in a.sources.split(",") if s], "model_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    rec = {"slug": a.slug, "title": a.title, "package_sha256": pkg_hash, "main_sha256": main_hash,
           "script_sha256": hashlib.sha256((header + main_src).encode()).hexdigest(),
           "package_files": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()},
           "kernel_sources": meta["kernel_sources"], "enable_internet": meta["enable_internet"]}
    (out / "SOURCE_BUILD.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("slug", "package_sha256", "main_sha256")}))


if __name__ == "__main__":
    main()
