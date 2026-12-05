"""
Entity Boundary Detection for EGCD.

Decides when the decoder should enter "entity mode" (trie-constrained)
vs remain in "free mode" (unconstrained explanatory text).

Three strategies implemented (paper ablation):

  Option A — Heuristic: context + top-k overlap with entity-start tokens
  Option B — NER-guided: run NER on partial generation, detect entity onset
  Option C — Hidden-state classifier (placeholder for learned approach)

For the paper: Option A is the default (simple, fast, no extra model).
"""

from __future__ import annotations

from typing import FrozenSet, List, Optional, Set

import torch


class HeuristicEntityDetector:
    """
    Option A: Detect entity boundaries heuristically.

    Triggers entity mode when:
      1. The model's top-k logits overlap with known entity-start token IDs
      2. The preceding context ends with a "connector" (verb, prep, punctuation)

    Connector detection uses a fixed set of tokens encoding common biomedical
    connectors: "targets", "inhibits", "activates", "binds", "the protein",
    "including", commas, colons, "and", "or", etc.
    """

    def __init__(
        self,
        entity_start_tokens: FrozenSet[int],
        tokenizer,
        top_k: int = 10,
        connector_words: Optional[List[str]] = None,
    ):
        self.entity_start_tokens = entity_start_tokens
        self.top_k = top_k

        if connector_words is None:
            connector_words = [
                "protein", "targets", "inhibits", "activates", "binds",
                "including", "such as", "namely", "the", "and", "or",
                ",", ":", ";", "involves", "via", "through", "with",
                "receptor", "enzyme", "kinase", "gene",
            ]

        # Build set of connector token IDs
        self.connector_token_ids: Set[int] = set()
        for word in connector_words:
            for variant in (word, " " + word):
                ids = tokenizer.encode(variant, add_special_tokens=False)
                if ids:
                    self.connector_token_ids.add(ids[-1])

    def should_trigger(
        self,
        scores: torch.FloatTensor,
        input_ids: torch.LongTensor,
        gen_position: int,
    ) -> bool:
        """Return True if the next token should be constrained as entity-start."""
        if gen_position == 0:
            # First generated token: always trigger (same as TCD step-0)
            top_k_ids = set(scores[0].topk(self.top_k).indices.tolist())
            return bool(top_k_ids & self.entity_start_tokens)

        # Check top-k overlap
        top_k_ids = set(scores[0].topk(self.top_k).indices.tolist())
        if not (top_k_ids & self.entity_start_tokens):
            return False

        # Check preceding context
        last_token = int(input_ids[0, -1].item())
        return last_token in self.connector_token_ids


class ContextWindowDetector:
    """
    Option B (simplified): Look at the last N tokens and use pattern matching
    to detect whether the model is about to generate a biomedical entity.

    Patterns that suggest entity follows:
        "... targets the protein <ENTITY>"
        "... inhibits <ENTITY>"
        "... including <ENTITY>, <ENTITY>, and <ENTITY>"
        "... activates <ENTITY> through ..."
    """

    def __init__(
        self,
        entity_start_tokens: FrozenSet[int],
        tokenizer,
        context_window: int = 5,
        trigger_patterns: Optional[List[List[str]]] = None,
    ):
        self.entity_start_tokens = entity_start_tokens
        self.tokenizer = tokenizer
        self.context_window = context_window

        if trigger_patterns is None:
            trigger_patterns = [
                ["targets", "the", "protein"],
                ["inhibits"],
                ["activates"],
                ["binds", "to"],
                ["including"],
                ["such", "as"],
                ["and"],  # in entity lists
            ]

        # Encode patterns as token-ID suffixes
        self.pattern_suffixes: List[List[int]] = []
        for pattern in trigger_patterns:
            text = " ".join(pattern)
            ids = tokenizer.encode(" " + text, add_special_tokens=False)
            if ids:
                self.pattern_suffixes.append(ids)

    def should_trigger(
        self,
        scores: torch.FloatTensor,
        input_ids: torch.LongTensor,
        gen_position: int,
    ) -> bool:
        """Return True if context matches a trigger pattern."""
        top_k_ids = set(scores[0].topk(10).indices.tolist())
        if not (top_k_ids & self.entity_start_tokens):
            return False

        # Check if recent tokens match any trigger pattern suffix
        recent = input_ids[0, -self.context_window:].tolist()
        for suffix in self.pattern_suffixes:
            if len(suffix) <= len(recent):
                if recent[-len(suffix):] == suffix:
                    return True

        return False


def build_connector_token_set(tokenizer, extra_words: Optional[List[str]] = None) -> Set[int]:
    """
    Build a set of token IDs that typically precede biomedical entities.

    Used by EGCDProcessor's connector_tokens parameter for the simplest trigger.
    """
    base_words = [
        "protein", "targets", "target", "inhibits", "inhibitor",
        "activates", "activation", "binds", "binding",
        "including", "such as", "namely", "specifically",
        "the", "and", "or", ",", ":", ";",
        "involves", "via", "through", "with", "by",
        "receptor", "enzyme", "kinase", "phosphatase",
        "gene", "channel", "transporter",
    ]
    if extra_words:
        base_words.extend(extra_words)

    token_ids: Set[int] = set()
    for word in base_words:
        for variant in (word, " " + word):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if ids:
                token_ids.add(ids[-1])
    return token_ids
