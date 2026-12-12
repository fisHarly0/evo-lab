"""Build clean evo-lab-colab.zip upload archive for Google Colab T4."""

from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"
OUT_ZIP = DIST_DIR / "evo-lab-colab.zip"

INCLUDE_FILES = ["pyproject.toml", "README.md"]
INCLUDE_DIRS = ["evo_lab", "notebooks", "scripts", "tests"]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".venv", "node_modules", "runs", "viewer", "dist"}


def main() -> None:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    added: list[str] = []
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in INCLUDE_FILES:
            p = ROOT / rel
            if p.is_file():
                zf.write(p, arcname=rel)
                added.append(rel)
        for d in INCLUDE_DIRS:
            base = ROOT / d
            for p in sorted(base.rglob("*")):
                if not p.is_file():
                    continue
                if any(part in SKIP_PARTS for part in p.parts) or p.suffix in {".pyc", ".pyo"}:
                    continue
                rel = p.relative_to(ROOT).as_posix()
                zf.write(p, arcname=rel)
                added.append(rel)
    print(f"Packed {len(added)} files -> {OUT_ZIP} ({OUT_ZIP.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
