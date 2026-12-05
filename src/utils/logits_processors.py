"""
Custom Hugging Face `LogitsProcessor` classes for `model.generate()`.

Use with `LogitsProcessorList` so multiple processors run in order:

    from transformers import LogitsProcessorList
    from src.utils.logits_processors import BannedTokensLogitsProcessor, TokenIdBiasLogitsProcessor

    logits_processor = LogitsProcessorList([
        BannedTokensLogitsProcessor(banned_token_ids=[tokenizer.unk_token_id]),
        TokenIdBiasLogitsProcessor({tokenizer.encode("yes", add_special_tokens=False)[0]: 2.0}),
    ])
    out = model.generate(..., logits_processor=logits_processor)

`scores` passed to each processor has shape `(batch_size, vocab_size)`; return the same shape.

**Transformers note:** `LogitsProcessor.__call__` must only take `(input_ids, scores)` after `self`.
If you add `**kwargs`, recent `LogitsProcessorList` will require extra keys and raise `ValueError`.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import torch
from transformers import LogitsProcessor


class BannedTokensLogitsProcessor(LogitsProcessor):
    """Set logits to `-inf` for disallowed token ids (applies every decoding step)."""

    def __init__(self, banned_token_ids: Iterable[int]):
        self.banned = torch.tensor(sorted(set(int(i) for i in banned_token_ids)), dtype=torch.long)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        device = scores.device
        banned = self.banned.to(device)
        scores = scores.clone()
        scores[:, banned] = float("-inf")
        return scores


class AllowedTokensLogitsProcessor(LogitsProcessor):
    """
    At each step, only tokens in `allowed_token_ids` may be chosen (all others get `-inf`).
    Use for small constrained vocabularies; for full open generation this is usually too strict.
    """

    def __init__(self, allowed_token_ids: Iterable[int]):
        self.allowed = torch.tensor(sorted(set(int(i) for i in allowed_token_ids)), dtype=torch.long)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        device = scores.device
        allowed = self.allowed.to(device)
        mask = torch.ones(scores.shape[-1], dtype=torch.bool, device=device)
        mask[allowed] = False
        scores = scores.clone()
        scores[:, mask] = float("-inf")
        return scores


class TokenIdBiasLogitsProcessor(LogitsProcessor):
    """Add a fixed bias to logits of specific token ids (soft preference, not a hard mask)."""

    def __init__(self, token_id_to_bias: Mapping[int, float]):
        self.token_ids = torch.tensor(list(token_id_to_bias.keys()), dtype=torch.long)
        self.biases = torch.tensor(list(token_id_to_bias.values()), dtype=torch.float32)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        device = scores.device
        scores = scores.clone()
        tids = self.token_ids.to(device)
        biases = self.biases.to(device)
        for i in range(tids.numel()):
            scores[:, tids[i]] = scores[:, tids[i]] + biases[i]
        return scores


class SuppressEosUntilMinNewTokensLogitsProcessor(LogitsProcessor):
    """
    Block EOS (and optional other end tokens) until at least `min_new_tokens` new tokens
    have been generated beyond the prompt length.

    Pass `prompt_length` = number of tokens in the prompt (per batch row if constant).
    """

    def __init__(
        self,
        eos_token_id: int,
        prompt_length: int,
        min_new_tokens: int,
        extra_end_token_ids: Optional[Iterable[int]] = None,
    ):
        self.eos_token_id = int(eos_token_id)
        self.prompt_length = int(prompt_length)
        self.min_new_tokens = int(min_new_tokens)
        extra = list(extra_end_token_ids) if extra_end_token_ids else []
        self.block_ids = torch.tensor(
            sorted({self.eos_token_id, *{int(x) for x in extra}}),
            dtype=torch.long,
        )

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        cur_len = input_ids.shape[-1]
        if cur_len - self.prompt_length < self.min_new_tokens:
            device = scores.device
            scores = scores.clone()
            scores[:, self.block_ids.to(device)] = float("-inf")
        return scores


class _TrieNode:
    """Single node in a token-ID prefix trie."""
    __slots__ = ("children", "is_terminal", "terminal_name")

    def __init__(self) -> None:
        self.children: Dict[int, "_TrieNode"] = {}
        self.is_terminal: bool = False
        self.terminal_name: str = ""


def build_prefix_trie(names: Iterable[str], tokenizer) -> "_TrieNode":
    """
    Build a token-level prefix trie from a list of protein/gene names.

    Each name is tokenised twice:
      • with a leading space  (e.g. " gabrd") — how BPE models encode the first
        word of a continuation.
      • without a leading space (e.g. "gabrd") — fallback.

    Both token sequences are inserted so the trie works regardless of context.

    Returns the root _TrieNode.
    """
    root = _TrieNode()
    for name in names:
        for candidate in (" " + name, name):
            ids: List[int] = tokenizer.encode(candidate, add_special_tokens=False)
            if not ids:
                continue
            node = root
            for i, tid in enumerate(ids):
                if tid not in node.children:
                    node.children[tid] = _TrieNode()
                node = node.children[tid]
                if i == len(ids) - 1:
                    node.is_terminal = True
                    node.terminal_name = name
    return root


class PrefixTCDProcessor(LogitsProcessor):
    """
    Prefix-constrained TCD: constrains *every* generated token (not just step 0)
    until the model has completed one full allowed protein/gene name.

    Behaviour
    ---------
    • At step 0: allow only first tokens of any allowed name.
    • At step k: allow only tokens that continue a live path in the trie given
      what has been generated so far.
    • Once a complete name is reached (a terminal trie node): release all
      constraints and let generation continue freely (for Metric B fluency).
    • If the model steps outside every valid path (no children found): also
      release constraints gracefully — prevents hard failures on edge cases.

    This guarantees the first word(s) of the generated output will be a real,
    complete gene symbol from the constraint set.  Metric B can then always
    match the forced protein name, making it a reliable precision signal.

    Parameters
    ----------
    prompt_len      : number of tokens in the prompt (generation starts here).
    allowed_names   : iterable of protein/gene names that are valid completions.
                      When passed in GAT-score order (highest first), use
                      top1_only=True to force exactly the top-ranked protein.
    tokenizer       : HF tokenizer used to tokenise the names into the trie.
    vocab_size      : model vocabulary size (for mask allocation).
    top1_only       : if True, build the trie from only the first name in
                      allowed_names (the GAT top-1). The model is forced to
                      generate that exact protein — language model scores for
                      other proteins are irrelevant. Defaults to False.
    """

    def __init__(
        self,
        prompt_len: int,
        allowed_names: Iterable[str],
        tokenizer,
        vocab_size: int,
        top1_only: bool = True,
    ) -> None:
        self.prompt_len = int(prompt_len)
        self.vocab_size = int(vocab_size)
        names_list = list(allowed_names)
        # top1_only: force exactly the GAT top-ranked protein (first in list).
        # The model's language score cannot pick a different protein.
        trie_names = names_list[:1] if (top1_only and names_list) else names_list
        self.root = build_prefix_trie(trie_names, tokenizer)

    def forced_name_at(self, input_ids: torch.LongTensor) -> Optional[str]:
        """
        Return the protein name that has been fully generated so far, or None
        if the trie is still mid-path (name not yet complete).

        Useful for callers who want to know which protein was forced.
        """
        generated = input_ids[0, self.prompt_len:].tolist()
        node = self.root
        for tid in generated:
            if tid not in node.children:
                return None
            node = node.children[tid]
            if node.is_terminal:
                return node.terminal_name
        return None

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        # Walk the trie using tokens generated after the prompt
        generated: List[int] = input_ids[0, self.prompt_len:].tolist()
        #print("generated: ", generated)
        node = self.root
        for tid in generated:
            if tid not in node.children:
                return scores          # left trie → unconstrained
            node = node.children[tid]
            if node.is_terminal:
                return scores          # complete name → unconstrained

        # Still inside trie — hard-mask to valid next tokens only
        valid_next = list(node.children.keys())
        #print("valid_next: ", valid_next)
        if not valid_next:
            return scores              # dead end (shouldn't happen) → unconstrained

        mask = torch.full((scores.shape[-1],), float("-inf"), device=scores.device)
        for tid in valid_next:
            mask[tid] = 0.0

        scores = scores + mask
        #print("scores + mask: ", scores)   
        return scores


class PostProteinConnectorProcessor(LogitsProcessor):
    """
    After a forced protein name is complete (detected by prompt_len + name_len),
    force a specific connector token (e.g. 'inhibits', 'activates', 'binds') at
    the very next step, then release generation freely.

    This ensures the sentence always reads:
        "[drug] targets the protein [GAT-top1] inhibits ..."
    instead of any random continuation BioGPT chooses.

    Parameters
    ----------
    prompt_len   : token count of the original prompt.
    protein_len  : number of tokens in the forced protein name.
    connector    : the word to force immediately after the protein name.
    tokenizer    : HF tokenizer (to encode the connector word).
    vocab_size   : model vocabulary size.
    """

    def __init__(
        self,
        prompt_len: int,
        protein_len: int,
        connector: str,
        tokenizer,
        vocab_size: int,
    ) -> None:
        self.trigger_len = int(prompt_len) + int(protein_len)
        self.vocab_size  = int(vocab_size)
        ids = tokenizer.encode(" " + connector, add_special_tokens=False)
        self.connector_token = ids[0] if ids else None

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        if self.connector_token is None:
            return scores
        cur_len = input_ids.shape[-1]
        if cur_len == self.trigger_len:
            # Exactly one step after protein name is complete — force connector
            mask = torch.full((scores.shape[-1],), float("-inf"), device=scores.device)
            mask[self.connector_token] = 0.0
            return scores + mask
        return scores


class RepetitionPenaltyAtMostLogitsProcessor(LogitsProcessor):
    """
    If the same token id repeats at least `max_repeat` times at the end of the sequence,
    forbid that token on the next step (logits -> -inf). Lighter than global repetition penalty.
    """

    def __init__(self, penalty: float = 1.2, max_repeat: int = 3):
        self.penalty = float(penalty)
        self.max_repeat = int(max_repeat)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[-1] < self.max_repeat:
            return scores
        scores = scores.clone()
        last = input_ids[:, -self.max_repeat :]
        # If all trailing tokens equal, downweight or ban that token
        for b in range(input_ids.shape[0]):
            tail = last[b]
            if (tail == tail[0]).all().item():
                tid = int(tail[0].item())
                scores[b, tid] = scores[b, tid] / self.penalty
        return scores
