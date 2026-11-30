import argparse
import base64
import csv
import io
import json
import random
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import requests

from datasets import load_dataset
from PIL import ImageOps


ROOT = Path(__file__).resolve().parents[2]

DATASET_NAME = "TIGER-Lab/Mantis-Eval"

OLLAMA_URL = "http://localhost:11434"

FIDELITY_MODES = {
    "discard": None,
    "low": 128,
    "medium": 384,
    "high": 1024,
}


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model", default="qwen3.5:27b"
    )
    parser.add_argument(
        "--samples", type=int, default=12
    )
    parser.add_argument(
        "--seed", type=int, default=2026
    )
    parser.add_argument(
        "--context", type=int, default=16384
    )

    return parser.parse_args()


def check_ollama(model):
    response = requests.get(
        f"{OLLAMA_URL}/api/tags",
        timeout=30,
    )
    response.raise_for_status()

    models = response.json()["models"]

    for item in models:
        if item["name"] == model:
            return item

    raise RuntimeError(
        f"Model not found locally: {model}"
    )


def encode_image(image, max_side):
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    image.thumbnail(
        (max_side, max_side),
        resample=3,
    )

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="JPEG",
        quality=90,
    )

    payload = buffer.getvalue()

    return {
        "base64": base64.b64encode(
            payload
        ).decode("utf-8"),

        "bytes": len(payload),

        "width": image.width,
        "height": image.height,

        "pixels": image.width * image.height,
    }


def normalize_answer(answer):
    if answer is None:
        return None

    answer = str(answer).strip()

    try:
        parsed = json.loads(answer)
        if isinstance(parsed, dict):
            answer = str(parsed.get("answer", ""))
    except json.JSONDecodeError:
        pass

    answer = answer.strip().upper()

    match = re.fullmatch(
        r"\(?([A-E])\)?[.)]?",
        answer,
    )

    return match.group(1) if match else None

def build_prompt(sample, include_images):
    question = sample["question"]

    # Preserve image order while replacing
    # dataset-specific image placeholders.
    index = 0

    def replace_image(match):
        nonlocal index
        index += 1
        return f"[Image {index}]"

    question = re.sub(
        r"<image>",
        replace_image,
        question,
    )

    options = "\n".join(sample["options"])

    if include_images:
        context = (
            "The images are provided in their "
            "original order as Image 1, Image 2, etc."
        )
    else:
        context = (
            "The referenced images are unavailable."
        )

    return (
        f"{context}\n\n"
        f"Question: {question}\n\n"
        f"Options:\n{options}\n\n"
        "Choose the best option from the available options. "
        'Return only a JSON object such as {"answer": "A"}. '
        "Do not provide any explanation."
    )


def call_vlm(model, prompt, images, context_size,
             valid_letters="ABCDE"):

    schema = {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "enum": list(valid_letters),
            }
        },
        "required": ["answer"],
        "additionalProperties": False,
    }

    message = {
        "role": "user",
        "content": prompt,
    }

    if images:
        message["images"] = images

    payload = {
        "model": model,
        "messages": [message],
        "stream": False,
        "think": False,
        "format": schema,
        "keep_alive": "10m",
        "options": {
            "temperature": 0,
            "num_predict": 128,
            "num_ctx": context_size,
        },
    }

    start = time.perf_counter()

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json=payload,
        timeout=300,
    )
    response.raise_for_status()

    result = response.json()

    return {
        "answer": result["message"]["content"],
        "elapsed_seconds": time.perf_counter() - start,
        "prompt_tokens": result.get("prompt_eval_count"),
        "generated_tokens": result.get("eval_count"),
        "done_reason": result.get("done_reason"),
        "load_seconds": result.get("load_duration", 0) / 1e9,
    }


def evaluate_sample(sample, mode, args):
    max_side = FIDELITY_MODES[mode]

    representations = []

    if max_side is not None:
        representations = [
            encode_image(image, max_side)
            for image in sample["images"]
        ]

    prompt = build_prompt(
        sample,
        include_images=bool(representations),
    )

    result = call_vlm(
        model=args.model,
        prompt=prompt,
        images=[r["base64"] for r in representations],
        context_size=args.context,
        valid_letters="ABCDE"[:len(sample["options"])],
    )

    ground_truth = normalize_answer(
        sample["answer"]
    )

    prediction = normalize_answer(
        result["answer"]
    )

    return {
        "sample_id": str(sample["id"]),
        "category": sample["category"],
        "mode": mode,

        "num_original_images": len(
            sample["images"]
        ),

        "num_retained_images": len(
            representations
        ),

        "ground_truth": ground_truth,
        "prediction": prediction,
        "raw_answer": result["answer"],

        "correct": int(
            prediction == ground_truth
        ),

        "valid_response": int(
            prediction is not None
        ),

        "memory_bytes": sum(
            r["bytes"] for r in representations
        ),

        "total_pixels": sum(
            r["pixels"] for r in representations
        ),

        "prompt_tokens": result["prompt_tokens"],

        "generated_tokens": (
            result["generated_tokens"]
        ),

        "elapsed_seconds": (
            result["elapsed_seconds"]
        ),

        "load_seconds": result["load_seconds"],
        "done_reason": result["done_reason"],
    }


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()

    if args.samples <= 0:
        raise ValueError("--samples must be positive")

    model_info = check_ollama(args.model)

    print("Model:", args.model)
    print("Model digest:", model_info.get("digest"))

    dataset = load_dataset(
        DATASET_NAME,
        "mantis_eval",
        split="test",
    )

    metadata = dataset.select_columns([
        "id", "question_type", "question",
        "options", "answer",
    ])

    eligible = [
        i for i, sample in enumerate(metadata)
        if sample["question_type"] == "multi-choice"
        and 2 <= len(sample["options"]) <= 5
        and normalize_answer(sample["answer"]) is not None
    ]

    if args.samples > len(eligible):
        raise ValueError(
            f"Only {len(eligible)} eligible samples."
        )

    rng = random.Random(args.seed)
    rng.shuffle(eligible)

    selected = eligible[:args.samples]

    dataset = dataset.select(selected)

    print("Dataset:", DATASET_NAME)
    print("Eligible samples:", len(eligible))
    print("Selected samples:", len(dataset))

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_dir = (
        ROOT / "results" / "real_fidelity"
        / timestamp
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    config = {
        "dataset": DATASET_NAME,
        "model": args.model,
        "model_digest": model_info.get("digest"),
        "seed": args.seed,
        "context_size": args.context,
        "modes": FIDELITY_MODES,
        "selected_indices": selected,
        "selected_ids": list(dataset["id"]),
        "purpose": "development_only",
    }

    with (output_dir / "config.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(config, f, indent=2)

    rows = []

    raw_path = output_dir / "predictions.jsonl"

    with raw_path.open("w", encoding="utf-8") as f:

        for i, sample in enumerate(dataset):

            print(
                f"\nSample {i + 1}/{len(dataset)}"
                f" | ID={sample['id']}"
                f" | images={len(sample['images'])}"
                f" | GT={sample['answer']}",
                flush=True,
            )

            # Randomize execution order to reduce
            # systematic warm-up and latency effects.
            modes = list(FIDELITY_MODES)
            rng.shuffle(modes)

            for mode in modes:

                row = evaluate_sample(
                    sample, mode, args
                )

                rows.append(row)

                f.write(json.dumps(row) + "\n")
                f.flush()

                print(
                    f"{mode:10s}"
                    f" | pred={row['prediction']}"
                    f" | correct={row['correct']}"
                    f" | bytes={row['memory_bytes']}"
                    f" | tokens={row['prompt_tokens']}"
                    f" | time={row['elapsed_seconds']:.2f}s",
                    flush=True,
                )

    save_csv(
        output_dir / "fidelity_predictions.csv",
        rows,
    )

    summary = []

    print("\nREAL MULTIMODAL FIDELITY RESULTS")
    print("-" * 90)

    print(
        f"{'Mode':<12}"
        f"{'Accuracy':>12}"
        f"{'Mean KB':>12}"
        f"{'Tokens':>12}"
        f"{'Latency':>12}"
        f"{'Valid':>12}"
    )

    for mode in FIDELITY_MODES:

        group = [
            row for row in rows
            if row["mode"] == mode
        ]

        tokens = [
            row["prompt_tokens"]
            for row in group
            if row["prompt_tokens"] is not None
        ]

        result = {
            "mode": mode,
            "samples": len(group),

            "accuracy": float(np.mean([
                r["correct"] for r in group
            ])),

            "mean_kb": float(np.mean([
                r["memory_bytes"] / 1024
                for r in group
            ])),

            "mean_prompt_tokens": (
                float(np.mean(tokens))
                if tokens else float("nan")
            ),

            "mean_latency": float(np.mean([
                r["elapsed_seconds"]
                for r in group
            ])),

            "valid_response_rate": float(np.mean([
                r["valid_response"]
                for r in group
            ])),
        }

        summary.append(result)

        print(
            f"{mode:<12}"
            f"{result['accuracy']:12.4f}"
            f"{result['mean_kb']:12.2f}"
            f"{result['mean_prompt_tokens']:12.1f}"
            f"{result['mean_latency']:12.2f}"
            f"{result['valid_response_rate']:12.4f}"
        )

    save_csv(
        output_dir / "fidelity_summary.csv",
        summary,
    )

    print("\nSaved:", output_dir)


if __name__ == "__main__":
    main()