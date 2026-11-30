"""Build resumable NLVR2 counterfactual labels using a local Ollama VLM."""

import argparse
import base64
import csv
import hashlib
import io
import itertools
import json
import random
import time
from pathlib import Path

import requests
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
MODES = {"discard": None, "low": 128, "medium": 384}
ALLOCATIONS = list(itertools.product(MODES, repeat=2))
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": ["True", "False"]}},
    "required": ["answer"],
    "additionalProperties": False,
}
PROTOCOL = "nlvr2-mapped-images-json-1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def normalize_label(value):
    text = str(value).strip().lower()
    if text not in {"true", "false"}:
        raise ValueError(f"Invalid NLVR2 label: {value!r}")
    return text == "true"


def read_answer(raw):
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and set(obj) == {"answer"}:
            if obj["answer"] in ("True", "False"):
                return obj["answer"] == "True"
    except (TypeError, ValueError):
        pass
    return None


def encode_image(path, max_side):
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
    payload = buffer.getvalue()
    return {"base64": base64.b64encode(payload).decode("ascii"), "bytes": len(payload)}


def prepare_sample(record):
    images, metadata = [], []
    for field in ("image0", "image1"):
        path = Path(record[field])
        if not path.is_absolute():
            path = ROOT / path
        source = path.read_bytes()
        with Image.open(path) as image:
            width, height = ImageOps.exif_transpose(image).size
        candidates = {"discard": {"base64": None, "bytes": 0}}
        for mode, size in MODES.items():
            if size is not None:
                candidates[mode] = encode_image(path, size)
        images.append(candidates)
        metadata.append({
            "field": field, "path": str(path), "sha256": digest(source),
            "width": width, "height": height,
            "costs_bytes": {mode: value["bytes"] for mode, value in candidates.items()},
        })
    # Conservative grouping: retain both image identities and the identifier stem.
    # Verify the grouping across a larger dataset before splitting train/val/test.
    identifier = str(record["identifier"])
    return images, {
        "sample_id": identifier,
        "source_group_hint": "-".join(identifier.split("-")[:2]),
        "image_pair_sha256": digest("|".join(sorted(m["sha256"] for m in metadata)).encode()),
        "images": metadata,
    }


def build_prompt(sentence, allocation):
    positions = ["original LEFT image (image0)", "original RIGHT image (image1)"]
    retained = [positions[i] for i, mode in enumerate(allocation) if mode != "discard"]
    missing = [positions[i] for i, mode in enumerate(allocation) if mode == "discard"]
    mapping = "; ".join(f"attachment {i + 1} = {name}" for i, name in enumerate(retained)) or "none"
    unavailable = "; ".join(missing) or "none"
    return (
        "The original scene contains two images, one left and one right.\n"
        f"Available attachments in order: {mapping}.\n"
        f"Unavailable original images: {unavailable}.\n"
        "Judge whether the statement is true of the original pair of images. "
        "Do not reinterpret the remaining image as the other position. "
        "If evidence is incomplete, choose your best answer.\n"
        f"Statement: {sentence}\n"
        'Return only a JSON object with answer equal to "True" or "False".'
    )


def call_vlm(session, args, sentence, allocation, representations):
    images = [representations[i][mode]["base64"] for i, mode in enumerate(allocation)
              if mode != "discard"]
    message = {"role": "user", "content": build_prompt(sentence, allocation)}
    if images:
        message["images"] = images
    payload = {
        "model": args.model, "messages": [message], "stream": False,
        "think": False, "format": SCHEMA, "keep_alive": "10m",
        "options": {"temperature": 0, "seed": args.seed, "num_ctx": args.context,
                    "num_predict": 128},
    }
    start = time.perf_counter()
    response = session.post(f"{args.url}/api/chat", json=payload, timeout=(10, 300))
    response.raise_for_status()
    result = response.json()
    raw = result["message"]["content"]
    return {
        "raw_answer": raw, "prediction": read_answer(raw),
        "done_reason": result.get("done_reason"),
        "prompt_tokens": result.get("prompt_eval_count"),
        "generated_tokens": result.get("eval_count"),
        "elapsed_seconds": time.perf_counter() - start,
        "load_seconds": result.get("load_duration", 0) / 1e9,
    }


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def load_completed(path):
    rows = {}
    if path.exists():
        # Do not silently drop a corrupt or truncated journal.
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = (row["sample_id"], row["action_1"], row["action_2"])
                if key in rows or row["reward"] not in (0, 1) or not row["valid_response"]:
                    raise ValueError("duplicate or invalid completed label")
                rows[key] = row
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Invalid journal {path}, line {line_no}: {exc}") from exc
    return rows


def make_labels(rows):
    """Derive contrasts only from complete 3x3 reward tables."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["sample_id"], {})[(row["action_1"], row["action_2"])] = row
    labels = []
    for sample_id, group in grouped.items():
        if set(group) != set(ALLOCATIONS):
            continue
        baseline = group[("discard", "discard")]["reward"]
        for (a, b), row in group.items():
            r1 = group[(a, "discard")]["reward"]
            r2 = group[("discard", b)]["reward"]
            labels.append({
                "sample_id": sample_id, "action_1": a, "action_2": b,
                "memory_bytes": row["memory_bytes"], "reward": row["reward"],
                "baseline_reward": baseline, "delta_reward": row["reward"] - baseline,
                "utility_1": r1 - baseline, "utility_2": r2 - baseline,
                "interaction": row["reward"] - r1 - r2 + baseline,
            })
    return labels


def save_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def self_test():
    assert read_answer('{"answer":"False"}') is False
    assert read_answer('{"answer":"True"}') is True
    assert read_answer('{"answer":"Maybe"}') is None
    assert read_answer('True') is None
    assert normalize_label("False") is False
    assert len(ALLOCATIONS) == 9
    prompt = build_prompt("test", ("discard", "low"))
    assert "attachment 1 = original RIGHT" in prompt
    assert "Unavailable original images: original LEFT" in prompt
    rows = [{"sample_id": "test", "action_1": a, "action_2": b, "memory_bytes": 0,
             "reward": int(a != "discard" and b != "discard")} for a, b in ALLOCATIONS]
    assert len(make_labels(rows)) == 9
    target = next(r for r in make_labels(rows) if r["action_1"] == r["action_2"] == "low")
    assert target["interaction"] == 1 and target["delta_reward"] == 1
    assert make_labels(rows[:-1]) == []
    print("Self-test passed: answer parsing, image mapping, and counterfactual contrasts.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data/nlvr2/pilot/samples.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/nlvr2_counterfactual/pilot")
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--model", default="qwen3.5:27b")
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--url", default="http://localhost:11434")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    records = json.loads(args.input.read_text(encoding="utf-8"))
    if not 1 <= args.samples <= len(records):
        parser.error(f"--samples must be between 1 and {len(records)}")
    ids = [str(r["identifier"]) for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample identifiers")
    for record in records:
        normalize_label(record["label"])
    session = requests.Session()
    response = session.get(f"{args.url}/api/tags", timeout=30)
    response.raise_for_status()
    model = next((m for m in response.json()["models"] if m["name"] == args.model), None)
    if model is None or not model.get("digest"):
        raise RuntimeError(f"Local model not found: {args.model}")
    print(f"Model: {args.model} | digest: {model['digest']}", flush=True)
    prepared = [prepare_sample(r) for r in records]
    manifest = [metadata for _, metadata in prepared]
    config = {
        "protocol": PROTOCOL, "model": args.model, "model_digest": model["digest"],
        "source": str(args.input.resolve()), "source_sha256": digest(args.input.read_bytes()),
        "source_image_sha256": [[m["sha256"] for m in entry["images"]] for entry in manifest],
        "context": args.context, "seed": args.seed, "temperature": 0, "think": False,
        "num_predict": 128, "jpeg_quality": 90, "resize": "LANCZOS", "modes": MODES,
        "purpose": "development_only_viewer_assets",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "config.json"
    journal = args.output / "predictions.jsonl"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise RuntimeError("Run config changed. Use a new --output directory.")
    elif journal.exists():
        raise RuntimeError("Existing predictions without config. Use a new --output directory.")
    else:
        write_json(config_path, config)
    write_json(args.output / "memory_manifest.json", manifest)
    completed = load_completed(journal)
    print(f"Resuming: {len(completed)} valid labels already saved", flush=True)
    for i, (record, (representations, metadata)) in enumerate(zip(records[:args.samples], prepared[:args.samples])):
        sample_id = metadata["sample_id"]
        ground_truth = normalize_label(record["label"])
        allocations = ALLOCATIONS.copy()
        random.Random(args.seed + i).shuffle(allocations)
        print(f"\nSample {i + 1}/{args.samples}: {sample_id} | GT={ground_truth}", flush=True)
        for a, b in allocations:
            key = (sample_id, a, b)
            if key in completed:
                print(f"  ({a}, {b}) cached | reward={completed[key]['reward']}", flush=True)
                continue
            result = call_vlm(session, args, record["sentence"], (a, b), representations)
            valid = result["prediction"] is not None
            row = {
                "sample_id": sample_id, "action_1": a, "action_2": b,
                "sentence": record["sentence"], "ground_truth": ground_truth,
                "valid_response": valid,
                "reward": int(result["prediction"] == ground_truth) if valid else None,
                "memory_bytes": representations[0][a]["bytes"] + representations[1][b]["bytes"],
                **result,
            }
            if not valid:
                append_jsonl(args.output / "invalid_outputs.jsonl", row)
                raise RuntimeError(f"Invalid response for {key}: {result['raw_answer']!r}. "
                                   "Saved separately; rerun to retry without losing valid labels.")
            append_jsonl(journal, row)
            completed[key] = row
            print(f"  ({a}, {b}) reward={row['reward']} | bytes={row['memory_bytes']} "
                  f"| pred={row['prediction']} | time={row['elapsed_seconds']:.2f}s", flush=True)
    rows = list(completed.values())
    labels = make_labels(rows)
    save_csv(args.output / "counterfactual_labels.csv", labels)
    print("\nNLVR2 COUNTERFACTUAL LABEL SUMMARY")
    print(f"Complete tasks: {len(labels) // len(ALLOCATIONS)} | valid labels: {len(rows)}")
    if labels:
        for a, b in ALLOCATIONS:
            subset = [r for r in labels if (r["action_1"], r["action_2"]) == (a, b)]
            print(f"  ({a:7s}, {b:7s}) accuracy={sum(r['reward'] for r in subset)/len(subset):.4f} "
                  f"| mean bytes={sum(r['memory_bytes'] for r in subset)/len(subset):.1f}")
        print("Delta counts:", {v: sum(r["delta_reward"] == v for r in labels) for v in (-1, 0, 1)})
        print("Nonzero interaction labels:", sum(r["interaction"] != 0 for r in labels))
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
