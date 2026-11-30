import sys
from pathlib import Path

import numpy as np


# ============================================================
# Make project root importable
# ============================================================

ROOT = Path(
    __file__
).resolve().parents[1]

if str(ROOT) not in sys.path:

    sys.path.insert(
        0,
        str(ROOT),
    )


from bamo.envs.online_fidelity_env import (
    OnlineFidelityEnv,
)


# ============================================================
# Simple online salience policy
# ============================================================

def choose_action(
    observation,
):

    """
    A deliberately simple online heuristic.

    It only sees:
        - current memory salience
        - remaining budget
        - action mask

    It does NOT know future queries.
    """

    salience = float(
        observation[
            "current_salience"
        ]
    )

    action_mask = (
        observation[
            "action_mask"
        ]
    )

    # --------------------------------------------------------
    # Desired fidelity based only on current salience.
    # --------------------------------------------------------

    if salience >= 0.80:

        desired_level = 4

    elif salience >= 0.60:

        desired_level = 3

    elif salience >= 0.35:

        desired_level = 2

    else:

        desired_level = 1

    # --------------------------------------------------------
    # If desired action is too expensive,
    # decrease fidelity until feasible.
    # --------------------------------------------------------

    while (
        desired_level > 0
        and not action_mask[
            desired_level
        ]
    ):

        desired_level -= 1

    return int(
        desired_level
    )


# ============================================================
# Run one trajectory
# ============================================================

def run_episode(
    seed,
    budget,
    verbose=True,
):

    env = OnlineFidelityEnv(
        budget=budget,
        seed=seed,
    )

    observation = env.reset(
        seed=seed,
        budget=budget,
    )

    if verbose:

        print(
            "=" * 90
        )

        print(
            "ONLINE FIDELITY EPISODE"
        )

        print(
            "=" * 90
        )

        print(
            f"Seed:   {seed}"
        )

        print(
            f"Budget: {budget}"
        )

        print()

    while True:

        current_index = (
            observation[
                "current_index"
            ]
        )

        # ----------------------------------------------------
        # Leakage test:
        # future memory embeddings must be zero.
        # ----------------------------------------------------

        if current_index >= 0:

            future_embeddings = (
                observation[
                    "memory_embeddings"
                ][
                    current_index + 1:
                ]
            )

            assert np.allclose(
                future_embeddings,
                0.0,
            ), (
                "Future-memory leakage "
                "detected."
            )

        # ----------------------------------------------------
        # Verify current memory is visible but
        # not yet committed.
        # ----------------------------------------------------

        assert (
            observation[
                "memory_levels"
            ][
                current_index
            ]
            == -1
        )

        action = choose_action(
            observation
        )

        assert (
            observation[
                "action_mask"
            ][action]
        )

        salience = float(
            observation[
                "current_salience"
            ]
        )

        remaining_before = int(
            observation[
                "remaining_budget"
            ]
        )

        (
            next_observation,
            reward,
            done,
            info,
        ) = env.step(
            action
        )

        if verbose:

            print(
                f"t={current_index}"
                f" | "
                f"salience="
                f"{salience:.3f}"
                f" | "
                f"action="
                f"{action}"
                f" "
                f"("
                f"{info['chosen_level_name']}"
                f")"
                f" | "
                f"cost="
                f"{info['action_cost']:3d}"
                f" | "
                f"budget "
                f"{remaining_before:3d}"
                f" -> "
                f"{info['remaining_budget']:3d}"
                f" | "
                f"reward="
                f"{reward:.4f}"
            )

        observation = (
            next_observation
        )

        if done:

            break

    # ========================================================
    # Basic invariants
    # ========================================================

    assert (
        info[
            "total_cost"
        ]
        <= budget
    )

    assert len(
        info[
            "final_levels"
        ]
    ) == env.NUM_MEMORIES

    assert (
        0.0
        <= reward
        <= 1.0
    )

    if verbose:

        print()

        print(
            "-" * 90
        )

        print(
            "TERMINAL RESULT"
        )

        print(
            "-" * 90
        )

        print(
            "Final levels:",
            info[
                "final_levels"
            ],
        )

        print(
            "Total cost:",
            info[
                "total_cost"
            ],
        )

        print(
            "Remaining budget:",
            info[
                "remaining_budget"
            ],
        )

        print(
            "Answered queries:",
            f"{info['answered_queries']}"
            f"/"
            f"{info['query_count']}",
        )

        print(
            "Terminal reward:",
            f"{reward:.4f}",
        )

    return {
        "reward": (
            reward
        ),

        "levels": (
            info[
                "final_levels"
            ].copy()
        ),

        "total_cost": (
            info[
                "total_cost"
            ]
        ),
    }


# ============================================================
# Determinism test
# ============================================================

def test_determinism():

    result_a = run_episode(
        seed=12345,
        budget=320,
        verbose=False,
    )

    result_b = run_episode(
        seed=12345,
        budget=320,
        verbose=False,
    )

    assert np.array_equal(
        result_a[
            "levels"
        ],
        result_b[
            "levels"
        ],
    )

    assert np.isclose(
        result_a[
            "reward"
        ],
        result_b[
            "reward"
        ],
    )

    assert (
        result_a[
            "total_cost"
        ]
        == result_b[
            "total_cost"
        ]
    )

    print()

    print(
        "Determinism test: PASSED"
    )


# ============================================================
# Main
# ============================================================

def main():

    run_episode(
        seed=12345,
        budget=320,
        verbose=True,
    )

    test_determinism()

    print()

    print(
        "All online-environment "
        "tests passed."
    )


if __name__ == "__main__":

    main()