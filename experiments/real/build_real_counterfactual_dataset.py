import argparse
import csv
import itertools
import json
from datetime import datetime
from pathlib import Path

from datasets import load_dataset

from evaluate_visual_fidelity import (
    DATASET_NAME,
    FIDELITY_MODES,
    check_ollama,
    encode_image,
    call_vlm,
    normalize_answer,
    build_prompt,
)

ROOT = Path(__file__).resolve().parents[2]

SAMPLE_IDS = [
    "cw_12", "xh_12", "xh_46", "wc_23",
    "w_27", "w_33", "w_15", "xh_4",
]

MODES = tuple(FIDELITY_MODES)
BUDGET_FRACTIONS = (
    0.01, 0.015, 0.02, 0.03,
    0.05, 0.10, 0.25, 0.50, 1.00,
)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3.5:27b")
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--samples", type=int, default=2)
    return parser.parse_args()


def prepare_representations(images):
    representations = []

    for image in images:
        candidates = {"discard": None}

        for mode, size in FIDELITY_MODES.items():
            if size is not None:
                candidates[mode] = encode_image(image, size)

        representations.append(candidates)

    return representations


def build_allocation_prompt(sample, allocation):
    retained = [
        i + 1 for i, mode in enumerate(allocation)
        if mode != "discard"
    ]

    # Keep the original question and options.
    original = build_prompt(sample, include_images=True)
    question_block = original[original.index("Question:"):]

    if retained:
        mapping = ", ".join(
            f"Image {i}" for i in retained
        )
        context = (
            "The attached images correspond, in order, to: "
            f"{mapping}. Images not listed are unavailable."
        )
    else:
        context = "All referenced images are unavailable."

    return f"{context}\n\n{question_block}"


def evaluate_allocation(sample, allocation, representations, args):
    selected = [
        representations[i][mode]
        for i, mode in enumerate(allocation)
        if mode != "discard"
    ]

    prompt = build_allocation_prompt(sample, allocation)

    result = call_vlm(
        model=args.model,
        prompt=prompt,
        images=[r["base64"] for r in selected],
        context_size=args.context,
        valid_letters="ABCDE"[:len(sample["options"])],
    )

    prediction = normalize_answer(result["answer"])
    ground_truth = normalize_answer(sample["answer"])

    valid_letters = "ABCDE"[:len(sample["options"])]

    assert ground_truth in valid_letters

    valid = (
        prediction is not None
        and prediction in valid_letters
    )

    return {
        "sample_id": sample["id"],
        "category": sample["category"],
        "action_1": allocation[0],
        "action_2": allocation[1],
        "ground_truth": ground_truth,
        "prediction": prediction,
        "raw_answer": result["answer"],
        "valid_response": int(valid),
        "reward": int(valid and prediction == ground_truth),
        "memory_bytes": sum(r["bytes"] for r in selected),
        "prompt_tokens": result["prompt_tokens"],
        "elapsed_seconds": result["elapsed_seconds"],
        "done_reason": result["done_reason"],
        "generated_tokens": result["generated_tokens"], 
    }


def print_reward_matrix(rows):
    lookup = {
        (r["action_1"], r["action_2"]): r["reward"]
        for r in rows
    }

    print("\nCOUNTERFACTUAL REWARD MATRIX")
    print(f"{'Action':>12}" + "".join(
        f"{m:>12}" for m in MODES
    ))

    for a1 in MODES:
        print(f"{a1:>12}" + "".join(
            f"{lookup[(a1, a2)]:12d}" for a2 in MODES
        ))

    interaction = (
        lookup[("medium", "medium")]
        - lookup[("medium", "low")]
        - lookup[("low", "medium")]
        + lookup[("low", "low")]
    )

    print(f"\nLow-to-medium interaction: {interaction:+d}")

    return interaction


def analyze_budget_oracle(rows):
    high_cost = next(
        r["memory_bytes"] for r in rows
        if r["action_1"] == r["action_2"] == "high"
    )

    output = []

    print("\nBUDGET-CONSTRAINED ORACLE")

    for fraction in BUDGET_FRACTIONS:
        budget = int(high_cost * fraction)

        feasible = [
            r for r in rows
            if r["memory_bytes"] <= budget
        ]

        uniform = [
            r for r in feasible
            if r["action_1"] == r["action_2"]
        ]

        def key(row):
            return row["reward"], -row["memory_bytes"]

        best = max(feasible, key=key)
        best_uniform = max(uniform, key=key)

        gap = best["reward"] - best_uniform["reward"]
        cost_saving = None

        if best["reward"] == best_uniform["reward"] == 1:
            uniform_cost = best_uniform["memory_bytes"]

            if uniform_cost > 0:
                cost_saving = (
                    uniform_cost - best["memory_bytes"]
                ) / uniform_cost

        output.append({
            "sample_id": rows[0]["sample_id"],
            "budget_fraction": fraction,
            "budget_bytes": budget,
            "uniform_reward": best_uniform["reward"],
            "oracle_reward": best["reward"],
            "oracle_gap": gap,
            "best_action_1": best["action_1"],
            "best_action_2": best["action_2"],
            "oracle_cost": best["memory_bytes"],
            "uniform_cost": best_uniform["memory_bytes"],
            "cost_saving_ratio": cost_saving,
        })

        print(
            f"Budget={fraction:5.0%}"
            f" | uniform={best_uniform['reward']}"
            f" | oracle={best['reward']}"
            f" | gap={gap:+d}"
            f" | allocation="
            f"({best['action_1']}, {best['action_2']})"
        )

    return output


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()

    if not 1 <= args.samples <= len(SAMPLE_IDS):
        raise ValueError("--samples must be between 1 and 8")

    model_info = check_ollama(args.model)

    dataset = load_dataset(
        DATASET_NAME, "mantis_eval", split="test"
    )

    id_to_index = {
        sample_id: i
        for i, sample_id in enumerate(dataset["id"])
    }

    selected_ids = SAMPLE_IDS[:args.samples]
    selected = [id_to_index[sid] for sid in selected_ids]

    dataset = dataset.select(selected)

    output_dir = (
        ROOT / "results" / "real_counterfactual"
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    config = {
        "model": args.model,
        "model_digest": model_info.get("digest"),
        "context": args.context,
        "dataset": DATASET_NAME,
        "sample_ids": selected_ids,
        "modes": FIDELITY_MODES,
        "purpose": "development_only",
    }

    with (output_dir / "config.json").open("w") as f:
        json.dump(config, f, indent=2)

    all_rows = []
    oracle_rows = []
    interactions = []

    with (output_dir / "predictions.jsonl").open("w") as f:
        for sample in dataset:
            assert len(sample["images"]) == 2

            print(f"\nSample: {sample['id']}", flush=True)

            representations = prepare_representations(
                sample["images"]
            )

            rows = []

            for allocation in itertools.product(MODES, repeat=2):
                row = evaluate_allocation(
                    sample, allocation, representations, args
                )

                rows.append(row)
                all_rows.append(row)

                f.write(json.dumps(row) + "\n")
                f.flush()

                print(
                    f"{allocation}"
                    f" | reward={row['reward']}"
                    f" | cost={row['memory_bytes']}"
                    f" | pred={row['prediction']}",
                    flush=True,
                )

                if not row["valid_response"]:
                    print("Invalid:", repr(row["raw_answer"]))

            interaction = print_reward_matrix(rows)

            interactions.append({
                "sample_id": sample["id"],
                "interaction": interaction,
                "all_valid": int(all(
                    r["valid_response"] for r in rows
                )),
            })

            oracle_rows.extend(analyze_budget_oracle(rows))

    save_csv(output_dir / "counterfactual_rewards.csv", all_rows)
    save_csv(output_dir / "budget_oracle.csv", oracle_rows)
    save_csv(output_dir / "interactions.csv", interactions)

    print("\nAGGREGATE ORACLE GAP")

    for fraction in BUDGET_FRACTIONS:
        group = [
            r for r in oracle_rows
            if r["budget_fraction"] == fraction
        ]

        mean_gap = sum(
            r["oracle_gap"] for r in group
        ) / len(group)

        print(f"Budget={fraction:5.0%} | gap={mean_gap:.4f}")

    print("\nSaved:", output_dir)


if __name__ == "__main__":
    main()