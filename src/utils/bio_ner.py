"""
Biomedical NER + fuzzy entity linking for Metric B evaluation.

Pipeline
────────
  1. spaCy NER (en_ner_bionlp13cg_md) extracts gene/protein mention spans
     from the model's generated text.
  2. RapidFuzz fuzzy matching maps each extracted mention to the closest
     PrimeKG gene symbol (HGNC lowercase), using token-sort ratio.
  3. Matched symbols are compared against the drug's known targets to
     compute precision.

This resolves the common-name ↔ gene-symbol mismatch that makes exact
string matching fail (e.g. "gephyrin" → "gphn", "GABA-A receptor" → "gabra1").

Public API
──────────
  extract_gene_mentions(text)                         → List[str]
  fuzzy_match_to_kg(mention, protein_names, threshold) → Optional[str]
  evaluate_generation_ner(...)                         → (precision, correct, wrong, mappings)
"""

from __future__ import annotations

import re
import warnings
from typing import Dict, List, Optional, Set, Tuple

# ─────────────────────────────────────────────────────────────
# Greek letter → ASCII transliteration
# Biomedical text uses α/β/γ in protein names; gene symbols use a/b/g.
# e.g. "PKC-α" → "pkca", "TGF-β1" → "tgfb1"
# ─────────────────────────────────────────────────────────────
_GREEK = {
    "α": "a",  "β": "b",  "γ": "g",  "δ": "d",  "ε": "e",
    "ζ": "z",  "η": "h",  "θ": "th", "ι": "i",  "κ": "k",
    "λ": "l",  "μ": "m",  "ν": "n",  "ξ": "x",  "ο": "o",
    "π": "p",  "ρ": "r",  "σ": "s",  "τ": "t",  "υ": "u",
    "φ": "ph", "χ": "ch", "ψ": "ps", "ω": "o",
    # uppercase variants
    "Α": "a",  "Β": "b",  "Γ": "g",  "Δ": "d",  "Ε": "e",
    "Ζ": "z",  "Η": "h",  "Θ": "th", "Ι": "i",  "Κ": "k",
    "Λ": "l",  "Μ": "m",  "Ν": "n",  "Ξ": "x",  "Ο": "o",
    "Π": "p",  "Ρ": "r",  "Σ": "s",  "Τ": "t",  "Υ": "u",
    "Φ": "ph", "Χ": "ch", "Ψ": "ps", "Ω": "o",
}
_GREEK_RE = re.compile("|".join(re.escape(k) for k in _GREEK))


def _normalize(text: str) -> str:
    """Lowercase + Greek → ASCII + strip non-alphanumeric separators."""
    text = _GREEK_RE.sub(lambda m: _GREEK[m.group()], text)
    text = text.lower()
    # collapse hyphens/spaces between letters+digits so "pkc-a" → "pkca"
    text = re.sub(r"[-\s]+", "", text)
    return text.strip()

# ─────────────────────────────────────────────────────────────
# Blocklist — generic biochemistry terms NER tags as genes but
# are NOT specific gene names.  These would match many symbols
# via partial_ratio and produce false positives.
# ─────────────────────────────────────────────────────────────
_GENERIC_TERMS: set = {
    "atpase", "kinase", "receptor", "enzyme", "protein", "factor",
    "complex", "subunit", "domain", "family", "class", "type",
    "alpha", "beta", "gamma", "delta", "omega", "sigma",
    "aaa", "aaa+", "atp", "gtp", "gdp", "adp", "nad", "fad",
    "rna", "dna", "mrna", "rrna", "trna", "snrna",
    "membrane", "channel", "transporter", "ligand", "substrate",
    "inhibitor", "activator", "regulator", "cofactor",
    "phosphatase", "synthetase", "synthase", "hydrolase",
    "oxidase", "reductase", "transferase", "isomerase", "lyase",
    "polymerase", "helicase", "nuclease", "protease", "peptidase",
    "dehydrogenase", "hydroxylase", "methyltransferase",
    "acetylase", "ubiquitin", "coenzyme", "cytochrome",
    "calmodulin", "actin", "myosin", "tubulin", "integrin",
    "cadherin", "fibronectin", "collagen", "laminin",
}

# ─────────────────────────────────────────────────────────────
# NER model (lazy singleton)
# ─────────────────────────────────────────────────────────────

# Entity labels from en_ner_bionlp13cg_md that correspond to gene/protein
_GENE_LABELS: set = {
    "GENE_OR_GENE_PRODUCT",
    "PROTEIN",
    "RNA",
    "DNA",
}

_NLP = None


def _load_nlp():
    """Lazy-load the spaCy biomedical NER model (cached after first call)."""
    global _NLP
    if _NLP is not None:
        return _NLP

    try:
        import spacy

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            _NLP = spacy.load("en_ner_bionlp13cg_md")
        return _NLP
    except (OSError, ImportError):
        return None


# ─────────────────────────────────────────────────────────────
# Step 1 — NER extraction
# ─────────────────────────────────────────────────────────────

def _greek_to_ascii(text: str) -> str:
    """Replace only Greek letters with ASCII equivalents, preserving case/spacing.
    e.g. 'PKC-α' → 'PKC-a'  (NER was trained on ASCII text)
    """
    return _GREEK_RE.sub(lambda m: _GREEK[m.group()], text)


def scan_aliases_in_text(
    text: str,
    name_to_symbol: Dict[str, str],
    max_ngram: int = 4,
) -> List[str]:
    """
    Dictionary scan: find HGNC alias strings directly in the text without
    relying on NER tagging.  Returns a list of matched normalised gene symbols.

    Tokenises the normalised text into words, then checks 1- to max_ngram-grams
    against the alias dict.  This catches names the NER model misses (e.g. hERG
    tagged as ORGANISM, or short acronyms not in NER training data).
    """
    norm_text = _greek_to_ascii(text).lower()
    words = re.findall(r"[a-z0-9]+", norm_text)
    found: List[str] = []
    seen: set = set()
    for n in range(1, min(max_ngram + 1, len(words) + 1)):
        for i in range(len(words) - n + 1):
            phrase = "".join(words[i : i + n])   # no separator — matches normalised keys
            symbol = name_to_symbol.get(phrase)
            if symbol and symbol not in seen:
                seen.add(symbol)
                found.append(symbol)
    return found


def extract_gene_mentions(text: str) -> List[str]:
    """
    Return a list of (lowercased) gene/protein entity spans found in *text*
    by the biomedical NER model.

    Greek letters in the input are transliterated to ASCII before NER so the
    model sees e.g. 'PKC-a' instead of 'PKC-α' (which it was not trained on).

    Returns an empty list if the model is not installed or the text is empty.
    """
    nlp = _load_nlp()
    if nlp is None or not text.strip():
        return []

    ascii_text = _greek_to_ascii(text)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        doc = nlp(ascii_text)

    return [
        ent.text.strip().lower()
        for ent in doc.ents
        if ent.label_ in _GENE_LABELS
    ]


# ─────────────────────────────────────────────────────────────
# Step 2 — Fuzzy matching to PrimeKG gene symbols
# ─────────────────────────────────────────────────────────────

def fuzzy_match_to_kg(
    mention: str,
    protein_names: List[str],
    threshold: int = 80,
) -> Optional[str]:
    """
    Return the best-matching PrimeKG gene symbol for *mention*, or None
    if no match exceeds *threshold*.

    Uses RapidFuzz WRatio when installed; otherwise exact match, then a
    difflib ratio scan (slower, same cutoff).
    """
    if not mention or not protein_names:
        return None
    key = mention.lower()
    for p in protein_names:
        if p.lower() == key:
            return p
    try:
        from rapidfuzz import fuzz, process  # noqa: PLC0415
    except ImportError:
        from difflib import SequenceMatcher

        cutoff = threshold / 100.0
        best_name = None
        best = cutoff
        for p in protein_names:
            r = SequenceMatcher(None, key, p.lower()).ratio()
            if r >= best:
                best = r
                best_name = p
        return best_name

    result = process.extractOne(
        mention,
        protein_names,
        scorer=fuzz.WRatio,
        score_cutoff=threshold,
    )
    return result[0] if result is not None else None


# ─────────────────────────────────────────────────────────────
# Step 3 — Full Metric B evaluation
# ─────────────────────────────────────────────────────────────

def evaluate_generation_ner(
    generated: str,
    known_targets: Set[str],
    all_proteins: Set[str],
    name_to_symbol: Optional[Dict[str, str]] = None,
    min_mention_len: int = 4,
    fuzzy_threshold: int = 80,
) -> Tuple[Optional[float], List[str], List[str], List[Tuple[str, str]]]:
    """
    NER-based Metric B: extract gene/protein mentions from *generated* text,
    fuzzy-match each to PrimeKG gene symbols, then compute precision.

    Parameters
    ──────────
    generated       : free text generated by the LLM
    known_targets   : gene symbols that ARE targets of the query drug
    all_proteins    : full set of gene symbols in PrimeKG
    name_to_symbol  : optional dict {full_protein_name_lower → gene_symbol}.
                      When provided, NER mentions are first matched against
                      full protein names (e.g. "gephyrin" → "gphn"), then
                      against gene symbols directly.
                      Build from PrimeKG's y_name column.
    min_mention_len : ignore NER spans shorter than this (avoids e.g. "IL")
    fuzzy_threshold : primary token_sort_ratio cutoff (0–100);
                      partial_ratio fallback uses fuzzy_threshold − 8

    Returns
    ───────
    precision   : correct / (correct + wrong), or None if no entities matched
    correct     : list of gene symbols correctly identified (in known_targets)
    wrong       : list of gene symbols mentioned but NOT in known_targets
    mappings    : list of (mention_text, resolved_gene_symbol) for inspection
    """
    mentions = extract_gene_mentions(generated)
    # NOTE: do NOT return early here even if NER found nothing —
    # the alias-scan pass (Pass 2) runs independently of NER.

    # Normalised gene symbol list used for fuzzy matching
    gene_symbol_list = [_normalize(p) for p in all_proteins if len(_normalize(p)) >= min_mention_len]
    if not gene_symbol_list:
        return None, [], [], []
    # Mapping from normalised symbol back to original for resolved lookup
    norm_to_orig: Dict[str, str] = {_normalize(p): p for p in all_proteins}

    alias_corpus: List[str] = list(name_to_symbol.keys()) if name_to_symbol else []

    seen: set = set()
    correct: List[str] = []
    wrong:   List[str] = []
    mappings: List[Tuple[str, str]] = []

    # Pre-build normalised gene symbol set for exact-match lookups
    norm_symbol_map: Dict[str, str] = {
        _normalize(s): s for s in all_proteins
    }

    def _commit(raw_text: str, symbol: str) -> None:
        """Add a resolved gene symbol to results if not already seen."""
        if symbol in seen:
            return
        seen.add(symbol)
        mappings.append((raw_text, symbol))
        if symbol in known_targets:
            correct.append(symbol)
        else:
            wrong.append(symbol)

    # ── Pass 1: NER-based extraction + fuzzy matching ────────────────────────
    for raw_mention in mentions:
        clean = raw_mention.rstrip("+*-–— \t").strip()
        if not clean:
            continue
        if clean in _GENERIC_TERMS or clean.rstrip("s") in _GENERIC_TERMS:
            continue

        norm = _normalize(clean)
        if not norm:
            continue

        resolved: Optional[str] = None

        # Exact match against gene symbols (no length restriction)
        if norm in norm_symbol_map:
            resolved = norm_symbol_map[norm]

        # Exact match against alias dict
        if resolved is None and name_to_symbol:
            resolved = name_to_symbol.get(norm)

        # Fuzzy match (only for longer mentions to reduce false positives)
        if resolved is None and len(norm) >= min_mention_len:
            if alias_corpus and name_to_symbol:
                m = fuzzy_match_to_kg(norm, alias_corpus, fuzzy_threshold)
                if m is not None:
                    resolved = name_to_symbol[m]
            if resolved is None:
                m2 = fuzzy_match_to_kg(norm, gene_symbol_list, fuzzy_threshold)
                if m2 is not None:
                    resolved = norm_to_orig.get(m2, m2)

        if resolved:
            _commit(clean, resolved)

    # ── Pass 2: Dictionary scan for aliases NER missed ───────────────────────
    # Runs only when an alias dict is available; catches e.g. "hERG" which NER
    # may label as ORGANISM or miss entirely.
    if name_to_symbol:
        for symbol in scan_aliases_in_text(generated, name_to_symbol):
            orig_sym = norm_to_orig.get(symbol, symbol)
            _commit(f"[alias-scan: {symbol}]", orig_sym)

    if not correct and not wrong:
        return None, [], [], mappings

    precision = len(correct) / (len(correct) + len(wrong))
    return precision, correct, wrong, mappings


# ─────────────────────────────────────────────────────────────
# HGNC alias dictionary
# ─────────────────────────────────────────────────────────────

def load_hgnc_aliases(hgnc_path: str) -> Dict[str, str]:
    """
    Build a {alias_lower → hgnc_symbol_lower} mapping from the HGNC
    complete gene set TSV file (freely available from HGNC / Google Storage).

    Download once with:
        curl -L https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt \\
             -o dataset/hgnc/hgnc_complete_set.txt

    Each HGNC row contributes:
      • approved symbol   (e.g. "KCNH2")
      • approved name     (e.g. "potassium voltage-gated channel subfamily H member 2")
      • alias_symbol(s)   (e.g. "HERG|Kv11.1|erg1")
      • prev_symbol(s)    (e.g. "LQT2")
      • alias_name(s)

    Returns dict mapping every alias/name form → approved HGNC symbol,
    all lowercased and normalised (Greek → ASCII, separators removed).
    """
    try:
        import pandas as pd  # noqa: PLC0415
    except ImportError:
        return {}

    try:
        df = pd.read_csv(hgnc_path, sep="\t", low_memory=False)
    except FileNotFoundError:
        return {}

    alias_map: Dict[str, str] = {}

    for _, row in df.iterrows():
        symbol = str(row.get("symbol", "")).strip()
        if not symbol or symbol == "nan":
            continue
        sym_norm = _normalize(symbol)

        def _add(raw: str) -> None:
            for part in str(raw).split("|"):
                part = part.strip()
                if part and part != "nan":
                    alias_map[_normalize(part)] = sym_norm

        _add(symbol)
        for col in ("alias_symbol", "prev_symbol", "name", "alias_name", "prev_name"):
            _add(row.get(col, ""))

    return alias_map


# ─────────────────────────────────────────────────────────────
# Availability check
# ─────────────────────────────────────────────────────────────

def ner_available() -> bool:
    """Return True if the NER model and rapidfuzz are both importable."""
    try:
        from rapidfuzz import fuzz  # noqa: F401
        return _load_nlp() is not None
    except ImportError:
        return False
