from dataclasses import dataclass
from typing import Optional

import numpy as np


# ============================================================
# Hidden future query
# ============================================================

@dataclass(frozen=True)
class HiddenQuery:
    """
    A future query that is hidden from the agent while
    memory-fidelity decisions are being made.

    Example:
        memory_indices = (2, 6)
        required_levels = (3, 1)

    means:
        memory 2 must have fidelity >= 3
        memory 6 must have fidelity >= 1
    """

    memory_indices: tuple[int, ...]
    required_levels: tuple[int, ...]
    weight: float


# ============================================================
# Online sequential fidelity environment
# ============================================================

class OnlineFidelityEnv:
    """
    Sequential multimodal-memory fidelity environment.

    At each time step:
        1. A new memory item arrives.
        2. The agent observes only the current/past prefix.
        3. The agent chooses a fidelity level.
        4. The decision is irreversible in Step 8A.
        5. After all memories are processed, hidden future
           queries are evaluated.
        6. The agent receives a delayed terminal reward.

    This is intentionally lightweight and does not depend
    on Gymnasium yet.
    """

    # --------------------------------------------------------
    # Environment dimensions
    # --------------------------------------------------------

    NUM_MEMORIES = 8
    EMBED_DIM = 16
    NUM_TOPICS = 3

    # --------------------------------------------------------
    # Fidelity levels
    #
    # 0: discard
    # 1: coarse textual summary
    # 2: structured / detailed summary
    # 3: compressed visual evidence
    # 4: high-fidelity visual evidence
    # --------------------------------------------------------

    NUM_LEVELS = 5

    LEVEL_COSTS = np.asarray(
        [
            0,
            16,
            48,
            96,
            160,
        ],
        dtype=np.int32,
    )

    LEVEL_NAMES = (
        "discard",
        "summary",
        "structured",
        "compressed_visual",
        "high_fidelity_visual",
    )

    # --------------------------------------------------------
    # Synthetic episode generation
    # --------------------------------------------------------

    TOPIC_NOISE = 0.22

    NUM_QUERIES = 12

    ARITIES = np.asarray(
        [
            1,
            2,
            3,
            4,
        ],
        dtype=np.int64,
    )

    ARITY_PROBS = np.asarray(
        [
            0.25,
            0.40,
            0.25,
            0.10,
        ],
        dtype=np.float64,
    )

    # A future query may require different fidelity depths.
    REQUIRED_LEVELS = np.asarray(
        [
            1,
            2,
            3,
            4,
        ],
        dtype=np.int64,
    )

    REQUIRED_LEVEL_PROBS = np.asarray(
        [
            0.20,
            0.35,
            0.30,
            0.15,
        ],
        dtype=np.float64,
    )

    # ========================================================
    # Initialization
    # ========================================================

    def __init__(
        self,
        budget: int = 320,
        seed: int = 0,
    ):

        self.default_budget = int(
            budget
        )

        self.base_seed = int(
            seed
        )

        self._episode_counter = 0

        # Hidden episode data.
        self.embeddings = None
        self.salience = None
        self.topic_ids = None
        self.queries = None

        # Dynamic state.
        self.levels = None
        self.initial_budget = None
        self.remaining_budget = None
        self.t = None
        self.done = None

    # ========================================================
    # Utility
    # ========================================================

    @staticmethod
    def _normalize_rows(
        matrix: np.ndarray,
    ) -> np.ndarray:

        norms = np.linalg.norm(
            matrix,
            axis=1,
            keepdims=True,
        )

        norms = np.clip(
            norms,
            1e-8,
            None,
        )

        return (
            matrix
            / norms
        )

    # ========================================================
    # Generate hidden episode
    # ========================================================

    def _generate_hidden_episode(
        self,
        seed: int,
    ):

        rng = np.random.default_rng(
            seed
        )

        # ----------------------------------------------------
        # Latent semantic topics
        # ----------------------------------------------------

        topic_vectors = rng.normal(
            size=(
                self.NUM_TOPICS,
                self.EMBED_DIM,
            )
        ).astype(
            np.float32
        )

        topic_vectors = (
            self._normalize_rows(
                topic_vectors
            )
        )

        topic_ids = rng.integers(
            low=0,
            high=self.NUM_TOPICS,
            size=self.NUM_MEMORIES,
        )

        # ----------------------------------------------------
        # Memory embeddings
        #
        # Memories sharing a topic tend to be semantically
        # related.
        # ----------------------------------------------------

        noise = rng.normal(
            size=(
                self.NUM_MEMORIES,
                self.EMBED_DIM,
            )
        ).astype(
            np.float32
        )

        embeddings = (
            topic_vectors[
                topic_ids
            ]
            + self.TOPIC_NOISE
            * noise
        )

        embeddings = (
            self._normalize_rows(
                embeddings
            )
            .astype(
                np.float32
            )
        )

        # ----------------------------------------------------
        # Observable salience signal
        # ----------------------------------------------------

        salience = rng.uniform(
            low=0.05,
            high=1.0,
            size=self.NUM_MEMORIES,
        ).astype(
            np.float32
        )

        # ----------------------------------------------------
        # Hidden future queries
        # ----------------------------------------------------

        queries = (
            self._sample_hidden_queries(
                rng=rng,
                embeddings=embeddings,
                salience=salience,
            )
        )

        return (
            embeddings,
            salience,
            topic_ids.astype(
                np.int64
            ),
            queries,
        )

    # ========================================================
    # Future-query generator
    # ========================================================

    def _sample_hidden_queries(
        self,
        rng,
        embeddings: np.ndarray,
        salience: np.ndarray,
    ):

        queries = []

        anchor_weights = (
            salience.astype(
                np.float64
            )
            + 0.05
        )

        anchor_probs = (
            anchor_weights
            / anchor_weights.sum()
        )

        for _ in range(
            self.NUM_QUERIES
        ):

            # ------------------------------------------------
            # Number of memories required by this query
            # ------------------------------------------------

            arity = int(
                rng.choice(
                    self.ARITIES,
                    p=self.ARITY_PROBS,
                )
            )

            # ------------------------------------------------
            # First memory: salience-biased anchor
            # ------------------------------------------------

            anchor = int(
                rng.choice(
                    self.NUM_MEMORIES,
                    p=anchor_probs,
                )
            )

            selected = [
                anchor
            ]

            # ------------------------------------------------
            # Additional memories:
            # choose memories related to the anchor.
            # ------------------------------------------------

            while (
                len(selected)
                < arity
            ):

                candidates = np.asarray(
                    [
                        index
                        for index
                        in range(
                            self.NUM_MEMORIES
                        )
                        if index
                        not in selected
                    ],
                    dtype=np.int64,
                )

                # Embeddings are normalized, therefore
                # dot product == cosine similarity.
                similarities = (
                    embeddings[
                        candidates
                    ]
                    @ embeddings[
                        anchor
                    ]
                )

                semantic_scores = (
                    similarities
                    + 1.0
                ) / 2.0

                semantic_scores = (
                    np.maximum(
                        semantic_scores,
                        0.01,
                    )
                )

                candidate_salience = (
                    salience[
                        candidates
                    ].astype(
                        np.float64
                    )
                    + 0.05
                )

                weights = (
                    semantic_scores
                    ** 3
                    * candidate_salience
                )

                if (
                    weights.sum()
                    <= 0
                ):

                    probabilities = np.full(
                        len(candidates),
                        1.0
                        / len(candidates),
                        dtype=np.float64,
                    )

                else:

                    probabilities = (
                        weights
                        / weights.sum()
                    )

                chosen = int(
                    rng.choice(
                        candidates,
                        p=probabilities,
                    )
                )

                selected.append(
                    chosen
                )

            # ------------------------------------------------
            # Each required memory may need a different
            # fidelity depth.
            # ------------------------------------------------

            required_levels = (
                rng.choice(
                    self.REQUIRED_LEVELS,
                    size=arity,
                    p=(
                        self
                        .REQUIRED_LEVEL_PROBS
                    ),
                )
            )

            required_levels = tuple(
                int(level)
                for level
                in required_levels
            )

            # Cross-memory queries are slightly more valuable.
            weight = (
                1.0
                + 0.5
                * (
                    arity
                    - 1
                )
            )

            queries.append(
                HiddenQuery(
                    memory_indices=tuple(
                        selected
                    ),
                    required_levels=(
                        required_levels
                    ),
                    weight=float(
                        weight
                    ),
                )
            )

        return tuple(
            queries
        )

    # ========================================================
    # Reset
    # ========================================================

    def reset(
        self,
        seed: Optional[int] = None,
        budget: Optional[int] = None,
    ):

        if seed is None:

            seed = (
                self.base_seed
                + self._episode_counter
            )

            self._episode_counter += 1

        (
            self.embeddings,
            self.salience,
            self.topic_ids,
            self.queries,
        ) = (
            self._generate_hidden_episode(
                seed=int(
                    seed
                )
            )
        )

        if budget is None:

            budget = (
                self.default_budget
            )

        self.initial_budget = int(
            budget
        )

        if self.initial_budget < 0:

            raise ValueError(
                "Budget must be "
                "non-negative."
            )

        self.remaining_budget = (
            self.initial_budget
        )

        # -1 means the fidelity decision has not
        # been committed yet.
        self.levels = np.full(
            self.NUM_MEMORIES,
            -1,
            dtype=np.int64,
        )

        self.t = 0
        self.done = False

        return (
            self._get_observation()
        )

    # ========================================================
    # Action mask
    # ========================================================

    def _valid_action_mask(
        self,
    ) -> np.ndarray:

        if self.done:

            return np.zeros(
                self.NUM_LEVELS,
                dtype=bool,
            )

        return (
            self.LEVEL_COSTS
            <= self.remaining_budget
        )

    # ========================================================
    # Agent observation
    # ========================================================

    def _get_observation(
        self,
    ):

        # Future memories must remain invisible.
        visible_embeddings = np.zeros(
            (
                self.NUM_MEMORIES,
                self.EMBED_DIM,
            ),
            dtype=np.float32,
        )

        visible_salience = np.zeros(
            self.NUM_MEMORIES,
            dtype=np.float32,
        )

        arrived_mask = np.zeros(
            self.NUM_MEMORIES,
            dtype=np.float32,
        )

        committed_mask = np.zeros(
            self.NUM_MEMORIES,
            dtype=np.float32,
        )

        visible_levels = np.full(
            self.NUM_MEMORIES,
            -1,
            dtype=np.int64,
        )

        if self.done:

            # Terminal diagnostic observation.
            visible_embeddings[:] = (
                self.embeddings
            )

            visible_salience[:] = (
                self.salience
            )

            visible_levels[:] = (
                self.levels
            )

            arrived_mask[:] = 1.0
            committed_mask[:] = 1.0

            current_index = -1

            current_embedding = np.zeros(
                self.EMBED_DIM,
                dtype=np.float32,
            )

            current_salience = np.float32(
                0.0
            )

            time_index = (
                self.NUM_MEMORIES
            )

        else:

            # Current memory is visible,
            # future memories are not.
            visible_count = (
                self.t
                + 1
            )

            visible_embeddings[
                :visible_count
            ] = (
                self.embeddings[
                    :visible_count
                ]
            )

            visible_salience[
                :visible_count
            ] = (
                self.salience[
                    :visible_count
                ]
            )

            arrived_mask[
                :visible_count
            ] = 1.0

            # Only previous memories have committed
            # fidelity decisions.
            if self.t > 0:

                visible_levels[
                    :self.t
                ] = (
                    self.levels[
                        :self.t
                    ]
                )

                committed_mask[
                    :self.t
                ] = 1.0

            current_index = (
                self.t
            )

            current_embedding = (
                self.embeddings[
                    self.t
                ].copy()
            )

            current_salience = (
                np.float32(
                    self.salience[
                        self.t
                    ]
                )
            )

            time_index = (
                self.t
            )

        observation = {

            "time_index": int(
                time_index
            ),

            "current_index": int(
                current_index
            ),

            "current_embedding": (
                current_embedding
            ),

            "current_salience": (
                current_salience
            ),

            "memory_embeddings": (
                visible_embeddings
            ),

            "memory_salience": (
                visible_salience
            ),

            "memory_levels": (
                visible_levels
            ),

            "arrived_mask": (
                arrived_mask
            ),

            "committed_mask": (
                committed_mask
            ),

            "initial_budget": (
                np.float32(
                    self.initial_budget
                )
            ),

            "remaining_budget": (
                np.float32(
                    self.remaining_budget
                )
            ),

            "budget_fraction": (
                np.float32(
                    self.remaining_budget
                    / max(
                        self.initial_budget,
                        1,
                    )
                )
            ),

            "action_mask": (
                self
                ._valid_action_mask()
                .copy()
            ),
        }

        return observation

    # ========================================================
    # Reward evaluation
    # ========================================================

    def evaluate_levels(
        self,
        levels,
    ):

        """
        Evaluate a complete fidelity allocation
        against hidden future queries.

        This is environment-side information.
        The policy does not observe the queries.
        """

        levels = np.asarray(
            levels,
            dtype=np.int64,
        )

        if (
            levels.shape
            != (
                self.NUM_MEMORIES,
            )
        ):

            raise ValueError(
                "levels has wrong shape."
            )

        total_weight = sum(
            query.weight
            for query
            in self.queries
        )

        achieved_weight = 0.0
        answered_queries = 0

        for query in self.queries:

            answered = all(
                levels[
                    memory_index
                ]
                >= required_level

                for (
                    memory_index,
                    required_level,
                )
                in zip(
                    query.memory_indices,
                    query.required_levels,
                )
            )

            if answered:

                achieved_weight += (
                    query.weight
                )

                answered_queries += 1

        reward = (
            achieved_weight
            / total_weight
        )

        return (
            float(
                reward
            ),
            int(
                answered_queries
            ),
        )

    # ========================================================
    # Transition
    # ========================================================

    def step(
        self,
        action: int,
    ):

        if self.done:

            raise RuntimeError(
                "Episode already finished."
            )

        if not isinstance(
            action,
            (
                int,
                np.integer,
            ),
        ):

            raise TypeError(
                "Action must be an integer."
            )

        action = int(
            action
        )

        if (
            action < 0
            or action
            >= self.NUM_LEVELS
        ):

            raise ValueError(
                f"Invalid action: "
                f"{action}"
            )

        action_mask = (
            self._valid_action_mask()
        )

        if not action_mask[
            action
        ]:

            raise ValueError(
                "Action exceeds remaining "
                "budget."
            )

        memory_index = (
            self.t
        )

        action_cost = int(
            self.LEVEL_COSTS[
                action
            ]
        )

        # ----------------------------------------------------
        # Commit irreversible fidelity decision
        # ----------------------------------------------------

        self.levels[
            memory_index
        ] = action

        self.remaining_budget -= (
            action_cost
        )

        # Move time forward.
        self.t += 1

        terminal = (
            self.t
            >= self.NUM_MEMORIES
        )

        # ----------------------------------------------------
        # Sparse delayed reward
        # ----------------------------------------------------

        if terminal:

            self.done = True

            (
                reward,
                answered_queries,
            ) = (
                self.evaluate_levels(
                    self.levels
                )
            )

        else:

            reward = 0.0
            answered_queries = None

        info = {

            "memory_index": (
                memory_index
            ),

            "chosen_level": (
                action
            ),

            "chosen_level_name": (
                self.LEVEL_NAMES[
                    action
                ]
            ),

            "action_cost": (
                action_cost
            ),

            "remaining_budget": int(
                self.remaining_budget
            ),
        }

        if terminal:

            info.update(
                {

                    "terminal_reward": (
                        float(
                            reward
                        )
                    ),

                    "answered_queries": (
                        int(
                            answered_queries
                        )
                    ),

                    "query_count": (
                        len(
                            self.queries
                        )
                    ),

                    "total_cost": int(
                        self.initial_budget
                        - self.remaining_budget
                    ),

                    "final_levels": (
                        self.levels.copy()
                    ),
                }
            )

        observation = (
            self._get_observation()
        )

        return (
            observation,
            float(
                reward
            ),
            bool(
                self.done
            ),
            info,
        )