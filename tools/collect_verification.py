"""Collect existing test evidence for source delivery without rerunning training."""
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    destination = root / "verification"
    destination.mkdir(exist_ok=True)
    for source in (root / "outputs/smoke/training_report.json",
                   root / "outputs/smoke/full_model_report.json",
                   root / "weights/initialization_check.json"):
        if not source.is_file():
            raise FileNotFoundError(source)
        if source.name == "initialization_check.json":
            initialization = json.loads(source.read_text(encoding="utf-8"))
            relative = "weights/" + str(initialization["checkpoint"]).replace("\\", "/").split("/")[-1]
            initialization["checkpoint"] = relative
            for item in initialization["models"].values():
                item["path"] = relative
            (destination / source.name).write_text(
                json.dumps(initialization, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        else:
            shutil.copyfile(source, destination / source.name)
    raw = (root / "outputs/unit_tests.log").read_bytes()
    log = raw.decode("utf-16") if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else raw.decode("utf-8")
    found = re.search(r"Ran (\d+) tests in ([\d.]+)s", log)
    assert found and re.search(r"\bOK\s*$", log), "Unit test log did not report success"
    (destination / "unit_tests.log").write_text(log, encoding="utf-8")
    packages = ["torch", "torchvision", "numpy", "scipy", "Pillow", "PyYAML",
                "pycocotools", "faster-coco-eval", "tensorboard", "packaging"]
    report = dict(passed=True, tests=int(found[1]), elapsed_seconds=float(found[2]),
                  python=sys.version, packages={name: importlib.metadata.version(name) for name in packages},
                  research_accuracy_evidence=False)
    (destination / "test_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
