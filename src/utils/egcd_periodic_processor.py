"""
EGCD with forced periodic entity slots.

Instead of relying on a top-k trigger (which rarely fires mid-generation for
BioGPT), this processor alternates deterministic ENTITY / FREE phases:

    ENTITY → FREE(N tokens) → ENTITY → FREE(N) → …  for K entity slots

Every ENTITY slot is trie-constrained (hard −∞ or soft penalty), so each
completed slot yields a KG-valid entity when the path stays on the trie.
FREE spans are unconstrained.

Supports:
  - soft_penalty: finite logit penalty instead of hard −∞ (fluency ablation)
  - secondary_trie_root: hybrid mode — slot 0 uses primary trie, later slots
    use the secondary (e.g. local then ontology)
"""

from __future__ import annotations

from typing import List, Optional, Set, Tuple

import torch
from transformers import LogitsProcessor

from src.utils.logits_processors import _TrieNode


class EGCDPeriodicProcessor(LogitsProcessor):
    """
    Forced-periodic Entity-Grounded Constrained Decoding.

    Parameters
    ----------
    prompt_len : int
        Number of tokens in the prompt.
    trie_root : _TrieNode
        Primary ontology / neighborhood trie (used for slot 0, or all slots).
    vocab_size : int
        Model vocabulary size.
    n_entity_slots : int
        Maximum number of forced entity slots (K).
    free_slot_length : int
        Unconstrained tokens between entity slots.
    max_entity_tokens : int
        Safety cap: release ENTITY mode if a name has not completed by then.
    ban_completed : bool
        Prefer entities not already emitted on later slots.
    eos_token_id : int | None
        Ban EOS in ENTITY mode (and in FREE until K slots complete).
    soft_penalty : float | None
        If None, hard-mask disallowed tokens with −∞.
        If set (e.g. 5.0 or 10.0), subtract this value from disallowed logits
        (theorem (a) no longer holds with certainty).
    secondary_trie_root : _TrieNode | None
        If set, slots after the first use this trie (hybrid local→ontology).
    """

    def __init__(
        self,
        prompt_len: int,
        trie_root: "_TrieNode",
        vocab_size: int,
        n_entity_slots: int = 4,
        free_slot_length: int = 8,
        max_entity_tokens: int = 8,
        ban_completed: bool = True,
        eos_token_id: Optional[int] = None,
        soft_penalty: Optional[float] = None,
        secondary_trie_root: Optional["_TrieNode"] = None,
    ) -> None:
        self.prompt_len = int(prompt_len)
        self.trie_root = trie_root
        self.secondary_trie_root = secondary_trie_root
        self.vocab_size = int(vocab_size)
        self.n_entity_slots = int(n_entity_slots)
        self.free_slot_length = int(free_slot_length)
        self.max_entity_tokens = int(max_entity_tokens)
        self.ban_completed = bool(ban_completed)
        self.eos_token_id = eos_token_id
        self.soft_penalty = (
            None if soft_penalty is None else float(soft_penalty)
        )

        self._phase: str = "ENTITY"
        self._slots_completed: int = 0
        self._entity_start_pos: int = 0
        self._free_start_pos: int = 0
        self._entity_spans: List[Tuple[int, int, str]] = []
        self._active_trie: "_TrieNode" = trie_root

    def reset(self) -> None:
        """Reset between generations."""
        self._phase = "ENTITY"
        self._slots_completed = 0
        self._entity_start_pos = 0
        self._free_start_pos = 0
        self._entity_spans = []
        self._active_trie = self.trie_root

    @property
    def grounded_entities(self) -> List[Tuple[int, int, str]]:
        """(start_pos, end_pos, entity_name) for each completed ENTITY slot."""
        return list(self._entity_spans)

    @property
    def n_slots_completed(self) -> int:
        return self._slots_completed

    def _select_trie_for_slot(self, slot_index: int) -> "_TrieNode":
        """Slot 0 → primary; later slots → secondary if hybrid, else primary."""
        if slot_index == 0 or self.secondary_trie_root is None:
            return self.trie_root
        return self.secondary_trie_root

    def _used_names(self) -> Set[str]:
        return {name.lower() for (_, _, name) in self._entity_spans if name}

    def _subtree_has_unused(self, node: "_TrieNode", used: Set[str]) -> bool:
        if node.is_terminal and node.terminal_name.lower() not in used:
            return True
        for child in node.children.values():
            if self._subtree_has_unused(child, used):
                return True
        return False

    def _allowed_start_tokens(self) -> List[int]:
        root = self._active_trie
        all_starts = list(root.children.keys())
        if not self.ban_completed or not self._entity_spans:
            return all_starts
        used = self._used_names()
        preferred = [
            tid for tid, child in root.children.items()
            if self._subtree_has_unused(child, used)
        ]
        return preferred if preferred else all_starts

    def _allowed_continuations(self, node: "_TrieNode") -> List[int]:
        children = list(node.children.keys())
        if not self.ban_completed or not self._entity_spans:
            return children
        used = self._used_names()
        preferred = [
            tid for tid, child in node.children.items()
            if self._subtree_has_unused(child, used)
        ]
        return preferred if preferred else children

    def _mask_to(self, scores: torch.FloatTensor, token_ids: List[int]) -> torch.FloatTensor:
        if not token_ids:
            return scores

        if self.soft_penalty is None:
            mask = torch.full(
                (scores.shape[-1],), float("-inf"), device=scores.device
            )
            for tid in token_ids:
                if 0 <= tid < scores.shape[-1]:
                    mask[tid] = 0.0
            out = scores + mask
        else:
            # Soft: penalize disallowed tokens by −λ (allowed unchanged)
            out = scores.clone()
            allowed = set(token_ids)
            penalty = -self.soft_penalty
            # Vectorized-ish: start from all-penalized, zero out allowed
            out = out + penalty
            for tid in allowed:
                if 0 <= tid < out.shape[-1]:
                    out[0, tid] = scores[0, tid]

        if self.eos_token_id is not None and 0 <= self.eos_token_id < out.shape[-1]:
            out[0, self.eos_token_id] = float("-inf")
        return out

    def _constrain_entity_start(self, scores: torch.FloatTensor) -> torch.FloatTensor:
        starts = self._allowed_start_tokens()
        if not starts:
            return scores
        return self._mask_to(scores, starts)

    def _enter_free(self, gen_pos: int) -> None:
        self._phase = "FREE"
        self._free_start_pos = gen_pos
        self._slots_completed += 1

    def _try_enter_entity(self, gen_pos: int) -> bool:
        """Start a new ENTITY slot if budget remains. Returns True if entered."""
        if self._slots_completed >= self.n_entity_slots:
            return False
        self._phase = "ENTITY"
        self._entity_start_pos = gen_pos
        self._active_trie = self._select_trie_for_slot(self._slots_completed)
        return True

    def _walk_entity(
        self, entity_tokens: List[int]
    ) -> Tuple[Optional["_TrieNode"], Optional[str], bool]:
        if not entity_tokens:
            return self._active_trie, None, False

        node = self._active_trie
        for tid in entity_tokens:
            if tid not in node.children:
                return None, None, True
            node = node.children[tid]

        if node.is_terminal:
            return node, node.terminal_name, False
        return node, None, False

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        cur_len = input_ids.shape[-1]
        gen_pos = cur_len - self.prompt_len
        if gen_pos < 0:
            return scores

        # Ensure slot-0 uses primary trie at the very start
        if gen_pos == 0 and self._slots_completed == 0:
            self._active_trie = self._select_trie_for_slot(0)

        generated: List[int] = input_ids[0, self.prompt_len :].tolist()

        # ── FREE phase ──
        if self._phase == "FREE":
            free_so_far = gen_pos - self._free_start_pos
            if free_so_far >= self.free_slot_length:
                if self._try_enter_entity(gen_pos):
                    return self._constrain_entity_start(scores)
                return scores
            if (
                self._slots_completed < self.n_entity_slots
                and self.eos_token_id is not None
                and 0 <= self.eos_token_id < scores.shape[-1]
            ):
                scores = scores.clone()
                scores[0, self.eos_token_id] = float("-inf")
            return scores

        # ── ENTITY phase ──
        entity_tokens = generated[self._entity_start_pos :]

        if not entity_tokens:
            return self._constrain_entity_start(scores)

        node, completed_name, left = self._walk_entity(entity_tokens)

        if completed_name is not None:
            end_pos = self._entity_start_pos + len(entity_tokens)
            self._entity_spans.append(
                (self._entity_start_pos, end_pos, completed_name)
            )
            self._enter_free(gen_pos)
            return scores

        # Soft mask (or bug): left trie without completing → release to FREE
        if left or node is None:
            self._enter_free(gen_pos)
            return scores

        if len(entity_tokens) >= self.max_entity_tokens:
            self._enter_free(gen_pos)
            return scores

        valid_next = self._allowed_continuations(node)
        if not valid_next:
            self._enter_free(gen_pos)
            return scores

        return self._mask_to(scores, valid_next)
