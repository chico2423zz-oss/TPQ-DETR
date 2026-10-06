"""Locate the bundled, pinned, unmodified official RT-DETRv2 implementation."""
from pathlib import Path
import sys


def ensure_upstream():
    source = Path(__file__).resolve().parents[1] / "upstream" / "RT-DETR" / "rtdetrv2_pytorch"
    if not (source / "src" / "__init__.py").exists():
        raise FileNotFoundError("Official source missing. Run: python tools/bootstrap_upstream.py")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    existing = sys.modules.get("src")
    if existing is not None and getattr(existing, "__file__", None):
        if not Path(existing.__file__).resolve().is_relative_to(source.resolve()):
            raise RuntimeError("Another package named src is already imported. Use a clean Python process.")
    return source
