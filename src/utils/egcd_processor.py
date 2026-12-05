"""
Entity-Grounded Constrained Decoding (EGCD) — LogitsProcessor.

Extends PrefixTCDProcessor from Paper 1 to constrain EVERY biomedical entity
in the generated text (not just the first), while leaving explanatory/connective
tokens unconstrained.

State machine:
    FREE → ENTITY   (entity-start token detected in top-k)
    ENTITY → FREE   (trie terminal reached = valid entity completed)
    ENTITY → FREE   (no valid trie children = graceful release)

Guarantee (Theorem 1):
    Every span generated in ENTITY mode belongs to the ontology trie.
    Spans generated in FREE mode are unconstrained (no guarantee).

Usage:
    from src.utils.egcd_processor import EGCDProcessor, build_ontology_trie
    from transformers import LogitsProcessorList

    trie_root = build_ontology_trie(protein_names, tokenizer)
    processor = EGCDProcessor(
        prompt_len=prompt_len,
        trie_root=trie_root,
        entity_start_tokens=entity_start_set,
        tokenizer=tokenizer,
        vocab_size=tokenizer.vocab_size,
    )
    out = model.generate(..., logits_processor=LogitsProcessorList([processor]))
"""

from __future__ import annotations

from enum import Enum, auto
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

import torch
from transformers import LogitsProcessor

from src.utils.logits_processors import _TrieNode, build_prefix_trie


class _DecoderState(Enum):
    FREE = auto()
    ENTITY = auto()


def build_ontology_trie(
    entity_names: Iterable[str],
    tokenizer,
    include_aliases: Optional[Dict[str, List[str]]] = None,
) -> Tuple["_TrieNode", FrozenSet[int]]:
    """
    Build a token-level prefix trie from a full ontology of entity names.

    Parameters
    ----------
    entity_names : all valid entity strings (e.g. HGNC symbols, drug names).
    tokenizer    : HF tokenizer for subword encoding.
    include_aliases : optional mapping canonical_name → [alias1, alias2, ...].
                      Each alias is also inserted into the trie, terminating at
                      the canonical name.

    Returns
    -------
    (root, entity_start_tokens) where:
        root                 = root _TrieNode of the trie
        entity_start_tokens  = frozenset of all first-token IDs (for trigger detection)
    """
    all_names: List[str] = list(entity_names)

    if include_aliases:
        for canonical, aliases in include_aliases.items():
            all_names.extend(aliases)

    root = build_prefix_trie(all_names, tokenizer)

    entity_start_tokens: Set[int] = set(root.children.keys())

    return root, frozenset(entity_start_tokens)


class EGCDProcessor(LogitsProcessor):
    """
    Entity-Grounded Constrained Decoding.

    Constrains every biomedical entity span in generated text to be a valid
    trie path, while leaving connective/explanatory text unconstrained.

    Key design decisions:
      - Step 0 is ALWAYS constrained (same guarantee as TCD — the first
        generated token must start a valid entity).
      - Subsequent steps use a trigger to detect entity-boundary onset:
        either top-k overlap with entity-start tokens, or connector context.
      - The trigger is deliberately aggressive (top_k_trigger=50 default)
        because the paper's goal is maximizing grounding, not fluency.

    Parameters
    ----------
    prompt_len          : number of tokens in the input prompt.
    trie_root           : root _TrieNode built from the ontology.
    entity_start_tokens : set of token IDs that can begin an entity.
    tokenizer           : HF tokenizer (for debugging / logging).
    vocab_size          : model vocabulary size.
    top_k_trigger       : how many top logits to check for entity-start overlap
                          when deciding whether to enter ENTITY mode after step 0.
    connector_tokens    : optional set of token IDs that are "connective" (verbs,
                          prepositions, punctuation). If provided, subsequent triggers
                          require the previous token to be connective. If None,
                          trigger purely on top-k overlap (most aggressive).
    force_step0         : if True (default), always constrain step 0 to a valid
                          entity start regardless of model's top-k. Set False for
                          ablation (pure trigger-based mode).
    """

    def __init__(
        self,
        prompt_len: int,
        trie_root: "_TrieNode",
        entity_start_tokens: FrozenSet[int],
        tokenizer,
        vocab_size: int,
        top_k_trigger: int = 50,
        connector_tokens: Optional[Set[int]] = None,
        force_step0: bool = True,
    ) -> None:
        self.prompt_len = int(prompt_len)
        self.trie_root = trie_root
        self.entity_start_tokens = entity_start_tokens
        self.tokenizer = tokenizer
        self.vocab_size = int(vocab_size)
        self.top_k_trigger = int(top_k_trigger)
        self.connector_tokens = connector_tokens
        self.force_step0 = force_step0

        # Internal state (reset between generations)
        self._state = _DecoderState.FREE
        self._trie_cursor: Optional[_TrieNode] = None
        self._entity_spans: List[Tuple[int, int, str]] = []  # (start, end, name)
        self._entity_start_pos: int = -1

    def reset(self) -> None:
        """Reset state between generations (call before each model.generate)."""
        self._state = _DecoderState.FREE
        self._trie_cursor = None
        self._entity_spans = []
        self._entity_start_pos = -1

    @property
    def grounded_entities(self) -> List[Tuple[int, int, str]]:
        """Return (start_pos, end_pos, entity_name) for all grounded entities."""
        return list(self._entity_spans)

    def _should_enter_entity_mode(
        self, scores: torch.FloatTensor, input_ids: torch.LongTensor, gen_pos: int
    ) -> bool:
        """Decide whether the next token should be constrained as an entity start."""
        # Step 0: always trigger if force_step0
        if gen_pos == 0 and self.force_step0:
            return True

        # Subsequent steps: check top-k overlap
        top_k_ids = scores[0].topk(min(self.top_k_trigger, scores.shape[-1])).indices.tolist()
        overlap = set(top_k_ids) & self.entity_start_tokens
        if not overlap:
            return False

        # If connector_tokens provided, require preceding connector
        if self.connector_tokens is not None and gen_pos > 0:
            last_token = int(input_ids[0, -1].item())
            if last_token not in self.connector_tokens:
                return False

        return True

    def _enter_entity_mode(
        self, scores: torch.FloatTensor, gen_pos: int
    ) -> torch.FloatTensor:
        """Transition to ENTITY mode and constrain to entity-start tokens."""
        self._state = _DecoderState.ENTITY
        self._trie_cursor = self.trie_root
        self._entity_start_pos = gen_pos

        valid_starts = list(self.trie_root.children.keys())
        mask = torch.full(
            (scores.shape[-1],), float("-inf"), device=scores.device
        )
        for tid in valid_starts:
            mask[tid] = 0.0
        constrained_scores = scores + mask

        # Advance cursor based on what will be chosen
        chosen = int(constrained_scores[0].argmax().item())
        if chosen in self.trie_root.children:
            next_node = self.trie_root.children[chosen]
            if next_node.is_terminal:
                self._entity_spans.append(
                    (self._entity_start_pos, gen_pos + 1, next_node.terminal_name)
                )
                self._state = _DecoderState.FREE
                self._trie_cursor = None
            else:
                self._trie_cursor = next_node

        return constrained_scores

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        cur_len = input_ids.shape[-1]
        gen_pos = cur_len - self.prompt_len  # 0-indexed generation position

        if gen_pos < 0:
            return scores

        # ── ENTITY mode: constrain to trie continuations ──
        if self._state == _DecoderState.ENTITY:
            assert self._trie_cursor is not None

            valid_next = list(self._trie_cursor.children.keys())
            if not valid_next:
                self._state = _DecoderState.FREE
                self._trie_cursor = None
                return scores

            mask = torch.full(
                (scores.shape[-1],), float("-inf"), device=scores.device
            )
            for tid in valid_next:
                mask[tid] = 0.0
            constrained_scores = scores + mask

            chosen = int(constrained_scores[0].argmax().item())
            if chosen in self._trie_cursor.children:
                next_node = self._trie_cursor.children[chosen]
                if next_node.is_terminal:
                    self._entity_spans.append(
                        (self._entity_start_pos, gen_pos + 1, next_node.terminal_name)
                    )
                    self._state = _DecoderState.FREE
                    self._trie_cursor = None
                else:
                    self._trie_cursor = next_node
            else:
                self._state = _DecoderState.FREE
                self._trie_cursor = None

            return constrained_scores

        # ── FREE mode: check if we should enter entity mode ──
        if self._should_enter_entity_mode(scores, input_ids, gen_pos):
            return self._enter_entity_mode(scores, gen_pos)

        # FREE mode, no trigger → unconstrained
        return scores


class EGCDProcessorNERVerify(LogitsProcessor):
    """
    Alternative EGCD variant: generate freely, then verify entities post-hoc.

    This is "Option B" — speculative generation with entity verification.
    Less intrusive than the state-machine approach but provides weaker
    guarantees (entities are checked after generation, not during).

    Use this for comparison / ablation against the primary EGCDProcessor.

    Strategy:
        1. Generate N tokens freely (no constraint)
        2. Run NER on the partial generation
        3. For each detected entity NOT in the ontology → mark as hallucinated
        4. Optionally: re-generate the hallucinated span under trie constraint

    This class does NOT intervene during decoding (returns scores unchanged).
    It is a post-processing evaluation tool. True EGCD (above) is the method.
    """

    def __init__(self, trie_root: "_TrieNode", tokenizer, entity_names: Set[str]):
        self.trie_root = trie_root
        self.tokenizer = tokenizer
        self.entity_names = entity_names

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        return scores  # No intervention during decoding

    def verify_generation(self, generated_text: str, ner_mentions: List[str]) -> dict:
        """
        Post-hoc verification of generated entities.

        Returns dict with:
            valid: list of entities found in ontology
            hallucinated: list of entities NOT in ontology
            precision: len(valid) / (len(valid) + len(hallucinated))
        """
        valid = []
        hallucinated = []
        for mention in ner_mentions:
            normalized = mention.lower().strip()
            if normalized in self.entity_names:
                valid.append(mention)
            else:
                hallucinated.append(mention)

        total = len(valid) + len(hallucinated)
        precision = len(valid) / total if total > 0 else 1.0

        return {
            "valid": valid,
            "hallucinated": hallucinated,
            "precision": precision,
            "total_entities": total,
        }
