#!/usr/bin/env python3
"""Repair H9c lock JSON files written with a literal backslash-n terminator.

This is a one-time, hash-checked repair for the H9c serializer bug. It:
- verifies the exact old H9c lock script and calibration runner;
- verifies the current H9c manifest and every manifest-listed file;
- removes only the erroneous final two bytes (literal \\n) from the six JSON artifacts;
- fixes the H9c writer to emit a real newline;
- rebuilds the H9c manifest and summary hashes;
- updates the calibration runner's two corresponding pinned hashes;
- creates a backup ZIP before modifying anything.

No model calls are made. Run from the BAMO repository root.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path

OLD_LOCK_SCRIPT_SHA = "4507a15742ed4f477017c534aede1272c2d9c9dd31d46f1098175d2e94ea7291"
OLD_CALIBRATION_SCRIPT_SHA = "c0a0b7afeb521b5c60a0a20eeb4c14112111f73897ba821d173541f4928e3c04"
OLD_MANIFEST_SHA = "b61fe1072cb4ca3fad64ac88f64d0ed312b2964516f3e1de55c129044143c1ed"
OLD_DUMP_LINE = 'def dump(path,obj): path.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\\\\n",encoding="utf-8")'
NEW_DUMP_LINE = 'def dump(path,obj): path.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\\n",encoding="utf-8")'
EXPECTED_FILES = {
    "review_decisions.json",
    "semantic_audit.json",
    "locked_probes.json",
    "episode_metrics.json",
    "evaluation_protocol.json",
}


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def digest(path: Path) -> str:
    return sha(path.read_bytes())


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2,
                        allow_nan=False) + "\n").encode("utf-8")


def atomic_write(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
        tmp = Path(f.name)
    os.replace(tmp, path)


def parse_bad_terminator(path: Path) -> tuple[object, bytes]:
    raw = path.read_bytes()
    require(raw.endswith(b"\\n"), f"Expected literal backslash-n terminator: {path}")
    body = raw[:-2]
    try:
        obj = json.loads(body)
    except Exception as exc:
        raise ValueError(f"JSON body is invalid after removing only the final literal \\n: {path}: {exc}") from exc
    return obj, body + b"\n"


def repair(root: Path) -> dict:
    root = root.resolve()
    lock_dir = root / "results/memgallery/h9_visual_semantic_lock_v1"
    lock_script = root / "experiments/memgallery/h9/lock_h9_visual_semantic_review.py"
    calibration_script = root / "experiments/memgallery/h9/acquire_h9_common_calibration.py"
    summary_path = lock_dir / "summary.json"
    manifest_path = lock_dir / "manifest.json"

    for p in (lock_dir, lock_script, calibration_script, summary_path, manifest_path):
        require(p.exists(), f"Missing required H9c repair input: {p}")

    lock_script_raw = lock_script.read_bytes()
    calibration_raw = calibration_script.read_bytes()
    current_lock_sha = sha(lock_script_raw)
    current_calibration_sha = sha(calibration_raw)
    require(current_lock_sha == OLD_LOCK_SCRIPT_SHA,
            f"Unexpected H9c lock script SHA: {current_lock_sha}; expected {OLD_LOCK_SCRIPT_SHA}")
    require(current_calibration_sha == OLD_CALIBRATION_SCRIPT_SHA,
            f"Unexpected H9d.1 calibration script SHA: {current_calibration_sha}; expected {OLD_CALIBRATION_SCRIPT_SHA}")
    require(OLD_DUMP_LINE.encode() in lock_script_raw,
            "The exact known-bad dump() line was not found; refusing to patch")
    require(lock_script_raw.count(OLD_DUMP_LINE.encode()) == 1,
            "Expected exactly one known-bad dump() line")

    summary_obj, _summary_normalized_old = parse_bad_terminator(summary_path)
    require(summary_obj.get("protocol") == "bamo-h9-visual-semantic-lock-v1",
            "Unexpected H9c summary protocol")
    require(summary_obj.get("status") == "h9_visual_semantic_review_locked_reward_plan_pending",
            "Unexpected H9c summary status")
    require(summary_obj.get("script_sha256") == OLD_LOCK_SCRIPT_SHA,
            "H9c summary does not identify the expected original lock script")
    require(summary_obj.get("manifest_sha256") == OLD_MANIFEST_SHA,
            "H9c summary manifest hash differs from the known H9c artifact")
    require(summary_obj.get("manifest_files") == 5,
            "Unexpected H9c manifest file count")

    # Verify the old manifest and every original file before changing anything.
    old_manifest_raw = manifest_path.read_bytes()
    require(sha(old_manifest_raw) == OLD_MANIFEST_SHA,
            "Original H9c manifest bytes do not match the locked SHA")
    require(old_manifest_raw.endswith(b"\\n"),
            "H9c manifest does not have the known literal backslash-n terminator")
    old_manifest = json.loads(old_manifest_raw[:-2])
    require(set(old_manifest) == EXPECTED_FILES,
            f"Unexpected H9c manifest inventory: {sorted(old_manifest)}")

    normalized_files: dict[str, bytes] = {}
    parsed_files = {}
    for name, expected_sha in old_manifest.items():
        path = lock_dir / name
        require(path.is_file(), f"Missing manifest-listed H9c artifact: {path}")
        raw = path.read_bytes()
        require(sha(raw) == expected_sha,
                f"Original H9c artifact hash mismatch before repair: {name}")
        obj, normalized = parse_bad_terminator(path)
        parsed_files[name] = obj
        normalized_files[name] = normalized

    # Fix the source serializer without changing any other source code.
    fixed_lock_script_raw = lock_script_raw.replace(
        OLD_DUMP_LINE.encode(), NEW_DUMP_LINE.encode(), 1
    )
    new_lock_sha = sha(fixed_lock_script_raw)

    # Rebuild the manifest over the corrected five JSON artifacts.
    new_manifest_obj = {name: sha(normalized_files[name]) for name in sorted(normalized_files)}
    new_manifest_raw = json_bytes(new_manifest_obj)
    new_manifest_sha = sha(new_manifest_raw)

    # Update summary's provenance and manifest linkage.
    summary_obj["script_sha256"] = new_lock_sha
    summary_obj["manifest_sha256"] = new_manifest_sha
    new_summary_raw = json_bytes(summary_obj)

    # Update only the two pins in the calibration runner that refer to repaired H9c artifacts.
    cal_text = calibration_raw.decode("utf-8")
    old_lock_pin = f'LOCK_SCRIPT_SHA = "{OLD_LOCK_SCRIPT_SHA}"'
    new_lock_pin = f'LOCK_SCRIPT_SHA = "{new_lock_sha}"'
    old_manifest_pin = f'manifest_sha256="{OLD_MANIFEST_SHA}"'
    new_manifest_pin = f'manifest_sha256="{new_manifest_sha}"'
    require(cal_text.count(old_lock_pin) == 1,
            "Expected exactly one old H9c lock-script pin in calibration runner")
    require(cal_text.count(old_manifest_pin) == 1,
            "Expected exactly one old H9c manifest pin in calibration runner")
    fixed_cal_text = cal_text.replace(old_lock_pin, new_lock_pin, 1).replace(old_manifest_pin, new_manifest_pin, 1)
    fixed_cal_raw = fixed_cal_text.encode("utf-8")

    # Validate all new JSON and all cross-file hashes before writing.
    for name, raw in normalized_files.items():
        json.loads(raw)
    json.loads(new_manifest_raw)
    json.loads(new_summary_raw)
    require({k: sha(v) for k, v in normalized_files.items()} == new_manifest_obj,
            "Internal rebuilt manifest validation failed")
    require(sha(new_manifest_raw) == summary_obj["manifest_sha256"],
            "Internal summary/manifest linkage failed")
    require(sha(fixed_lock_script_raw) == summary_obj["script_sha256"],
            "Internal summary/source-script linkage failed")

    # Make a recoverable backup outside the locked directory (so it cannot pollute the manifest).
    backup_path = root / "results/memgallery/h9c_json_terminator_repair_backup.zip"
    require(not backup_path.exists(), f"Backup already exists; refusing to overwrite: {backup_path}")
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(backup_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(lock_dir.iterdir()):
            if p.is_file():
                z.write(p, p.relative_to(root).as_posix())
        z.write(lock_script, lock_script.relative_to(root).as_posix())
        z.write(calibration_script, calibration_script.relative_to(root).as_posix())

    # Apply repaired artifacts and source pins.
    for name, raw in normalized_files.items():
        atomic_write(lock_dir / name, raw)
    atomic_write(manifest_path, new_manifest_raw)
    atomic_write(summary_path, new_summary_raw)
    atomic_write(lock_script, fixed_lock_script_raw)
    atomic_write(calibration_script, fixed_cal_raw)

    # Final on-disk verification matching the H9d.1 runner's checks.
    final_summary = json.loads(summary_path.read_bytes())
    final_manifest = json.loads(manifest_path.read_bytes())
    actual = {p.relative_to(lock_dir).as_posix(): digest(p)
              for p in lock_dir.rglob("*") if p.is_file()
              and p.name not in ("summary.json", "manifest.json", ".lock")}
    require(actual == final_manifest, "Final H9c manifest inventory/content mismatch")
    require(digest(manifest_path) == final_summary["manifest_sha256"],
            "Final H9c summary/manifest SHA mismatch")
    require(digest(lock_script) == final_summary["script_sha256"],
            "Final H9c summary/lock-script SHA mismatch")
    final_cal = calibration_script.read_text()
    require(new_lock_pin in final_cal and new_manifest_pin in final_cal,
            "Final H9d.1 source pins were not updated")

    return {
        "status": "h9c_json_terminator_repaired",
        "backup": backup_path.relative_to(root).as_posix(),
        "normalized_json_files": len(normalized_files) + 2,
        "old_lock_script_sha256": OLD_LOCK_SCRIPT_SHA,
        "new_lock_script_sha256": new_lock_sha,
        "old_manifest_sha256": OLD_MANIFEST_SHA,
        "new_manifest_sha256": new_manifest_sha,
        "summary_sha256": digest(summary_path),
        "calibration_script_sha256": digest(calibration_script),
        "model_calls": 0,
    }


def self_test() -> None:
    sample = b'{\n  "ok": true\n}\\n'
    obj = json.loads(sample[:-2])
    normalized = sample[:-2] + b"\n"
    assert obj == {"ok": True}
    assert json.loads(normalized) == {"ok": True}
    old = OLD_DUMP_LINE
    assert old.endswith('"\\\\n",encoding="utf-8")')
    assert NEW_DUMP_LINE.endswith('"\\n",encoding="utf-8")')
    assert old != NEW_DUMP_LINE
    print(json.dumps({"terminator_repair": "passed", "source_patch": "passed",
                      "model_calls": 0}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    print(json.dumps(repair(args.root), indent=2))


if __name__ == "__main__":
    main()
