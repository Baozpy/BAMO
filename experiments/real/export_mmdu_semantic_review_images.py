"""Export exact L representations and original images for the training-only pilot."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import build_mmdu_reward_pilot_v2 as base

def sha(data):
    return hashlib.sha256(data).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-plan", type=Path, default=Path("results/mmdu_reward/contextual_bank/split_plan.json"))
    p.add_argument("--observations", type=Path, default=Path("data/mmdu/audit/observations.json"))
    p.add_argument("--images", type=Path, default=Path("data/mmdu/mmdu_pics"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    plan = json.loads(args.split_plan.read_bytes())
    raw_obs = args.observations.read_bytes()
    if sha(raw_obs) != plan["source"]["observations.json"]:
        raise ValueError("Observation hash mismatch")
    if plan["protocol"] != "mmdu-contextual-bank-v1":
        raise ValueError("Unexpected protocol")
    obs = {str(o["episode_id"]): o for o in json.loads(raw_obs)}
    chosen = [min((m for m in plan["manifest"]["train"] if m["n"] == n),
                  key=lambda m: (m["text_increment_bytes"], str(m["episode_id"])))
              for n in (3, 4, 5)]
    if [str(m["episode_id"]) for m in chosen] != ["80", "73", "0"]:
        raise ValueError("Unexpected pilot selection")
    for m in chosen:
        print(f"episode={m['episode_id']} n={m['n']}")
    if args.plan:
        return
    index = base.index_images(args.images)
    payload, manifest = {}, []
    for m in chosen:
        eid = str(m["episode_id"])
        reps, meta = base.prepare_images(obs[eid], index)
        if len(reps) != m["n"] or len(meta) != len(m["images"]):
            raise ValueError("Memory count mismatch")
        for rep, actual, expected in zip(reps, meta, m["images"]):
            i = actual["image_id"]
            if i != expected["image_id"] or actual["source_path"] != expected["source_path"]:
                raise ValueError("Image identity mismatch")
            raw = Path(actual["resolved_path"]).read_bytes()
            low = rep["L"]
            if sha(raw) != expected["sha256"] or sha(low) != expected["representations"]["L"]["sha256"] or len(low) != expected["representations"]["L"]["bytes"]:
                raise ValueError(f"Image hash or size mismatch: {eid}/{i}")
            stem = f"episode_{eid}_image_{i}"
            lp = f"L/{stem}.jpg"
            rp = f"original/{stem}{Path(actual['resolved_path']).suffix.lower()}"
            payload[lp], payload[rp] = low, raw
            manifest.append({"episode_id": eid, "image_id": i, "low_path": lp, "original_path": rp,
                             "low_sha256": sha(low), "original_sha256": sha(raw), "low_bytes": len(low)})
    if len(manifest) != 12:
        raise ValueError("Expected 12 images")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", compression=ZIP_DEFLATED) as z:
        for name, data in payload.items():
            z.writestr(name, data)
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
    print(f"Verified images={len(manifest)}; saved {args.output}")

if __name__ == "__main__":
    main()
