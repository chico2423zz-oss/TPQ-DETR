"""Fetch hash-verified official PyPI wheels for the local CPython 3.10 venv.

Uses normal certificate-verified HTTPS through urllib. Run with an interpreter
whose HTTPS trust store is configured correctly; installation remains a
separate, explicitly targeted offline pip command.
"""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import parse_wheel_filename


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("packages", nargs="+")
    parser.add_argument("--destination", required=True)
    args = parser.parse_args()
    destination = Path(args.destination)
    destination.mkdir(parents=True, exist_ok=True)
    supported = list(cpython_tags((3, 10), ["cp310"], ["win_amd64"]))
    supported += list(compatible_tags((3, 10), "cp310", ["win_amd64"]))
    rank = {tag: index for index, tag in reversed(list(enumerate(supported)))}
    for specification in args.packages:
        name, _, version = specification.partition("==")
        endpoint = f"https://pypi.org/pypi/{name}/{version + '/' if version else ''}json"
        with urllib.request.urlopen(endpoint, timeout=60) as response:
            metadata = json.load(response)
        candidates = []
        for artifact in metadata["urls"]:
            if artifact["packagetype"] != "bdist_wheel":
                continue
            tags = parse_wheel_filename(artifact["filename"])[-1]
            scores = [rank[tag] for tag in tags if tag in rank]
            if scores:
                candidates.append((min(scores), artifact))
        if not candidates:
            raise RuntimeError(f"No Windows Python 3.10 wheel available for {specification}")
        artifact = min(candidates, key=lambda item: item[0])[1]
        path = destination / artifact["filename"]
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != artifact["digests"]["sha256"]:
            with urllib.request.urlopen(artifact["url"], timeout=120) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != artifact["digests"]["sha256"]:
                raise RuntimeError(f"SHA256 mismatch for {artifact['filename']}")
            path.write_bytes(content)
        print(path.name)


if __name__ == "__main__":
    main()
