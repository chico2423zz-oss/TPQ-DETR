"""Package source and verification only; exclude environments, data and weights."""
from pathlib import Path
import argparse
import zipfile


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(root.parent / "TPQ-DETR_source.zip"))
    args = parser.parse_args()
    destination = Path(args.output).resolve()
    excluded_roots = {".venv", "data", "weights", "outputs", "_downloads"}
    excluded_anywhere = {"__pycache__", ".git"}
    paths = [path for path in root.rglob("*") if path.is_file()
             and path.relative_to(root).parts[0] not in excluded_roots
             and not excluded_anywhere.intersection(path.relative_to(root).parts)
             and path.suffix not in {".pyc", ".pth", ".pt", ".zip"}]
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            archive.write(path, arcname=Path(root.name) / path.relative_to(root))
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
        assert "TPQ-DETR/tpq/model.py" in archive.namelist()
        assert "TPQ-DETR/upstream/RT-DETR/rtdetrv2_pytorch/src/data/__init__.py" in archive.namelist()
    print(f"Saved {len(paths)} files, {destination.stat().st_size:,} bytes: {destination}")


if __name__ == "__main__":
    main()
