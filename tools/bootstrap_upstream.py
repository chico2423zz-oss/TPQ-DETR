"""Download an immutable snapshot of the official Apache-2.0 RT-DETR source."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
import time
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parents[1]
REPO = "lyuwenyu/RT-DETR"


def fetch(url: str) -> bytes:
    error = None
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "TPQ-DETR-research-setup"})
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.read()
        except Exception as exc:
            error = exc
            print(f"Download attempt {attempt + 1} failed: {exc}", flush=True)
            time.sleep(1)
    raise RuntimeError(f"Could not download {url}") from error


def main() -> None:
    manifest_path = ROOT / "UPSTREAM.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        commit = manifest["commit"]
    else:
        commit = "main"
    destination = ROOT / "upstream" / "RT-DETR"
    if (destination / "rtdetrv2_pytorch" / "src").is_dir():
        print(f"Existing upstream source: {destination}")
        return
    print(f"Fetching official RT-DETR commit {commit}", flush=True)
    blob = fetch(f"https://codeload.github.com/{REPO}/zip/{commit}")
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        resolved_commit = archive.comment.decode("ascii").strip()
        if re.fullmatch(r"[0-9a-f]{40}", resolved_commit):
            commit = resolved_commit
        elif commit == "main":
            raise RuntimeError("Archive did not identify its immutable commit")
        for item in archive.infolist():
            components = Path(item.filename).parts[1:]
            if not components:
                continue
            relative = Path(*components)
            # Keep only the official v2 implementation and its license/documentation.
            if components[0] not in {"rtdetrv2_pytorch", "LICENSE", "README.md", "README_cn.md"}:
                continue
            output = (destination / relative).resolve()
            if not output.is_relative_to(destination.resolve()):
                raise ValueError("Unsafe archive member")
            if item.is_dir():
                output.mkdir(parents=True, exist_ok=True)
            else:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(archive.read(item))
    manifest = {
        "repository": f"https://github.com/{REPO}",
        "commit": commit,
        "archive_sha256": hashlib.sha256(blob).hexdigest(),
        "subdirectory": "rtdetrv2_pytorch",
        "license": "Apache-2.0",
        "note": "Official files are retained unmodified; TPQ extensions live in tpq/.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Ready: {destination}", flush=True)


if __name__ == "__main__":
    main()
