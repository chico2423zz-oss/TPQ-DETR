"""Download the official RT-DETRv2-S COCO checkpoint linked by upstream README."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

URL = "https://github.com/lyuwenyu/storage/releases/download/v0.2/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth")
    args = parser.parse_args()
    path = Path(args.output)
    if path.exists():
        raise FileExistsError(f"Already exists: {path}; not overwriting checkpoint.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".download")
    sha = hashlib.sha256()
    with urllib.request.urlopen(URL, timeout=60) as response, temporary.open("wb") as handle:
        while chunk := response.read(1024 * 1024):
            sha.update(chunk)
            handle.write(chunk)
    temporary.replace(path)
    path.with_suffix(".source.json").write_text(
        json.dumps(dict(url=URL, downloaded_sha256=sha.hexdigest(),
                        note="Digest records this download; upstream does not publish a reference SHA here."),
                   indent=2), encoding="utf-8")
    print(f"Saved official initialization weights: {path.resolve()}")


if __name__ == "__main__":
    main()
