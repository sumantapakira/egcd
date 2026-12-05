"""
Relation extraction and KG attribution for EGCD evaluation.

Extracts (entity₁, relation, entity₂) triples from generated biomedical text
and checks whether each triple is supported by a path in PrimeKG.

Metrics computed:
    - Relation Support Rate (RSR) = #KG-backed triples / #total triples
    - Unsupported Statement Rate  = 1 - RSR
    - Attribution depth: direct (1-hop), indirect (2-3 hop), unsupported

Usage:
    from src.utils.relation_extractor import RelationExtractor, RelationResult

    extractor = RelationExtractor(kg_edges, entity_names)
    result = extractor.evaluate_text(generated_text)
    print(f"RSR: {result.support_rate:.3f}")
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import re


@dataclass
class ExtractedTriple:
    """A (subject, relation, object) triple extracted from text."""
    subject: str
    relation: str
    object: str
    span_start: int = -1
    span_end: int = -1
    support_level: str = "unknown"  # "direct", "indirect_2hop", "indirect_3hop", "unsupported"
    kg_path: Optional[List[str]] = None


@dataclass
class RelationResult:
    """Aggregated relation attribution result for one generation."""
    triples: List[ExtractedTriple] = field(default_factory=list)
    n_supported_direct: int = 0
    n_supported_indirect: int = 0
    n_unsupported: int = 0

    @property
    def total(self) -> int:
        return len(self.triples)

    @property
    def support_rate(self) -> float:
        if self.total == 0:
            return 1.0
        return (self.n_supported_direct + self.n_supported_indirect) / self.total

    @property
    def unsupported_rate(self) -> float:
        return 1.0 - self.support_rate

    def to_dict(self) -> dict:
        return {
            "total_triples": self.total,
            "supported_direct": self.n_supported_direct,
            "supported_indirect": self.n_supported_indirect,
            "unsupported": self.n_unsupported,
            "support_rate": round(self.support_rate, 4),
            "unsupported_rate": round(self.unsupported_rate, 4),
            "triples": [
                {
                    "subject": t.subject,
                    "relation": t.relation,
                    "object": t.object,
                    "support_level": t.support_level,
                }
                for t in self.triples
            ],
        }


# Biomedical relation verbs (for pattern-based extraction)
_RELATION_VERBS = [
    "inhibits", "activates", "targets", "binds", "phosphorylates",
    "regulates", "modulates", "interacts with", "suppresses",
    "stimulates", "blocks", "enhances", "degrades", "transports",
    "metabolizes", "catalyzes", "encodes", "expresses",
    "downregulates", "upregulates", "associates with",
]

# Pattern 1: <entity> <verb> <entity> (e.g., "metformin inhibits kcnj11")
_RELATION_PATTERN = re.compile(
    r"(\b[A-Za-z][A-Za-z0-9_/-]{1,}\b)\s+"
    r"(" + "|".join(re.escape(v) for v in _RELATION_VERBS) + r")\s+"
    r"(\b[A-Za-z][A-Za-z0-9_/-]{1,}\b)",
    re.IGNORECASE,
)

# Pattern 2: "targets of <drug> include <entity>, <entity>, and <entity>"
_LIST_PATTERN = re.compile(
    r"(?:targets?|substrates?|inhibitors?|ligands?)\s+(?:of|for)\s+"
    r"(\b[A-Za-z][A-Za-z0-9_/-]+\b)\s+"
    r"(?:include|are|is)\s+"
    r"(.+?)(?:\.|$)",
    re.IGNORECASE,
)

# Pattern 3: "<drug> targets <entity>, <entity> and <entity>"
_VERB_LIST_PATTERN = re.compile(
    r"(\b[A-Za-z][A-Za-z0-9_/-]+\b)\s+"
    r"(?:targets|inhibits|activates|binds|regulates)\s+"
    r"(.+?)(?:\.|$)",
    re.IGNORECASE,
)

_ENTITY_IN_LIST = re.compile(r"\b([A-Za-z][A-Za-z0-9_/-]{1,})\b")


class RelationExtractor:
    """
    Extract biomedical relations from text and check KG support.

    Parameters
    ----------
    kg_edges    : list of (source, relation, target) tuples from PrimeKG.
    entity_names: set of all valid entity names (for filtering non-entities).
    max_hops    : maximum path length for indirect support (default 3).
    """

    def __init__(
        self,
        kg_edges: List[Tuple[str, str, str]],
        entity_names: Set[str],
        max_hops: int = 3,
    ):
        self.entity_names = {e.lower() for e in entity_names}
        self.max_hops = max_hops

        # Build adjacency for BFS path checking
        self.adj: Dict[str, Set[str]] = defaultdict(set)
        self.direct_edges: Set[Tuple[str, str]] = set()
        for src, rel, tgt in kg_edges:
            src_l, tgt_l = src.lower(), tgt.lower()
            self.adj[src_l].add(tgt_l)
            self.adj[tgt_l].add(src_l)  # undirected for path checking
            self.direct_edges.add((src_l, tgt_l))

    def _is_entity(self, text: str) -> bool:
        """Check if a string is a known entity."""
        return text.lower().strip() in self.entity_names

    def extract_triples(self, text: str) -> List[ExtractedTriple]:
        """Extract (subject, relation, object) triples from generated text."""
        triples = []
        seen: Set[Tuple[str, str]] = set()

        # Strategy 1: direct "<entity> <verb> <entity>"
        for match in _RELATION_PATTERN.finditer(text):
            subj, rel, obj = match.group(1), match.group(2), match.group(3)
            if self._is_entity(subj) and self._is_entity(obj):
                key = (subj.lower(), obj.lower())
                if key not in seen:
                    seen.add(key)
                    triples.append(ExtractedTriple(
                        subject=subj.lower(),
                        relation=rel.lower(),
                        object=obj.lower(),
                        span_start=match.start(),
                        span_end=match.end(),
                    ))

        # Strategy 2: "targets of <drug> include X, Y, and Z"
        for match in _LIST_PATTERN.finditer(text):
            subj = match.group(1)
            entity_list_str = match.group(2)
            if not self._is_entity(subj):
                continue
            for ent_match in _ENTITY_IN_LIST.finditer(entity_list_str):
                obj = ent_match.group(1)
                if self._is_entity(obj) and obj.lower() != subj.lower():
                    key = (subj.lower(), obj.lower())
                    if key not in seen:
                        seen.add(key)
                        triples.append(ExtractedTriple(
                            subject=subj.lower(),
                            relation="targets",
                            object=obj.lower(),
                            span_start=match.start(),
                            span_end=match.end(),
                        ))

        # Strategy 3: "<drug> targets X, Y and Z"
        for match in _VERB_LIST_PATTERN.finditer(text):
            subj = match.group(1)
            entity_list_str = match.group(2)
            if not self._is_entity(subj):
                continue
            for ent_match in _ENTITY_IN_LIST.finditer(entity_list_str):
                obj = ent_match.group(1)
                if self._is_entity(obj) and obj.lower() != subj.lower():
                    key = (subj.lower(), obj.lower())
                    if key not in seen:
                        seen.add(key)
                        triples.append(ExtractedTriple(
                            subject=subj.lower(),
                            relation="targets",
                            object=obj.lower(),
                            span_start=match.start(),
                            span_end=match.end(),
                        ))

        return triples

    def _find_path_bfs(self, source: str, target: str) -> Optional[List[str]]:
        """BFS from source to target, return path or None."""
        if source == target:
            return [source]
        visited = {source}
        queue = [(source, [source])]
        while queue:
            node, path = queue.pop(0)
            if len(path) > self.max_hops:
                break
            for neighbor in self.adj.get(node, set()):
                if neighbor == target:
                    return path + [neighbor]
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))
        return None

    def check_support(self, triple: ExtractedTriple) -> ExtractedTriple:
        """Check whether a triple is supported by KG evidence."""
        src, obj = triple.subject.lower(), triple.object.lower()

        # Direct edge?
        if (src, obj) in self.direct_edges or (obj, src) in self.direct_edges:
            triple.support_level = "direct"
            triple.kg_path = [src, obj]
            return triple

        # Indirect path?
        path = self._find_path_bfs(src, obj)
        if path is not None:
            hops = len(path) - 1
            triple.support_level = f"indirect_{hops}hop"
            triple.kg_path = path
            return triple

        triple.support_level = "unsupported"
        return triple

    def evaluate_text(self, generated_text: str) -> RelationResult:
        """Full pipeline: extract triples, check support, compute RSR."""
        triples = self.extract_triples(generated_text)
        result = RelationResult()

        for triple in triples:
            checked = self.check_support(triple)
            result.triples.append(checked)
            if checked.support_level == "direct":
                result.n_supported_direct += 1
            elif checked.support_level.startswith("indirect"):
                result.n_supported_indirect += 1
            else:
                result.n_unsupported += 1

        return result
