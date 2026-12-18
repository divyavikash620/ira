import hashlib, json, zipfile
from pathlib import Path

root = Path(".")
out_dir = root / "checkpoints"
out_dir.mkdir(exist_ok=True)
zip_path = out_dir / "pre_phase2_checkpoint.zip"
manifest = {"files": {}}
skip_dirs = {".venv", "__pycache__", ".pytest_cache", ".git", "checkpoints", "models", "logs"}

with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in skip_dirs for part in rel.parts):
            continue
        if rel.name == "ira_memory.db":
            continue
        zf.write(p, rel.as_posix())
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        manifest["files"][rel.as_posix()] = {"bytes": p.stat().st_size, "sha256": h}

(out_dir / "pre_phase2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"Checkpoint created: {zip_path} ({zip_path.stat().st_size} bytes, {len(manifest['files'])} files)")
