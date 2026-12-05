# EGCD code example

Periodic ontology-constrained decoding for biomedical text. This folder is enough to run the decoder checks, score a sentence against a PrimeKG slice, and generate one continuation with BioGPT.

Run every command from this directory.

## Requirements

Python packages used by the scripts:

- `torch`
- `transformers`
- `pandas`

BioGPT weights are not stored here. `scripts/run_biogpt_example.py` loads `microsoft/biogpt` from the Hugging Face cache and downloads it on the first run. The model is about 2.9 GB.

`dataset/primekg/kg.csv` is a 2.5 MB drug–protein slice (25,653 edges), not the full PrimeKG table.

## Checks that do not load a model

```bash
python3 scripts/test_egcd_periodic.py
python3 scripts/test_egcd_artifact_mitigation.py
python3 scripts/test_egcd_task_metrics.py
python3 scripts/test_sample_kg.py
```

| Script | What it checks |
|---|---|
| `test_egcd_periodic.py` | A toy trie: two forced entity slots, then a soft penalty instead of a hard mask. Also checks detector recall on a fixed string. |
| `test_egcd_artifact_mitigation.py` | Removal of `ABSTRACT TRUNCATED` debris and the artifact score. |
| `test_egcd_task_metrics.py` | Relation-mention rate, shared-target recall, and the MoA / DDI prompt text. |
| `test_sample_kg.py` | Loads the bundled slice, samples 8 drugs (seed 42), and scores a sentence that names one real neighbour. |

## One BioGPT generation

```bash
python3 scripts/run_biogpt_example.py
```

The default drug is imatinib, with \(K{=}4\) entity slots, 6 free tokens between slots, and 40 new tokens, on CPU. The trie is that drug's neighbours in the bundled slice. The script prints the continuation, the grounded slot names, and the entity grounding precision of that one string.

```bash
python3 scripts/run_biogpt_example.py --drug sildenafil --max-new-tokens 32
python3 scripts/run_biogpt_example.py --device cpu
```

A drug name that is absent from the slice exits with an error. This run is a smoke test. It does not reproduce the \(n{=}500\) tables.

## Layout

| Path | Role |
|---|---|
| `src/utils/egcd_periodic_processor.py` | ENTITY / FREE schedule |
| `src/utils/egcd_processor.py` | Ontology trie and the trigger-based decoder |
| `src/utils/logits_processors.py` | Token trie and Prefix-TCD |
| `src/utils/egcd_baselines.py` | Beam and constrained-beam baselines |
| `src/utils/egcd_artifact_mitigation.py` | Cleanup and schedule reranking |
| `src/utils/egcd_task_metrics.py` | EGP-related task metrics (MoA / DDI) |
| `src/utils/bio_ner.py` | Mention detection used by EGP. spaCy is optional; the code falls back to a dictionary scan. |
| `src/utils/relation_extractor.py` | Relation support over generated text |
| `src/utils/entity_boundary_detector.py` | Connector tokens between entity spans |
| `scripts/egcd_batch_eval.py` | Generation helpers and EGP / detector recall |
| `scripts/primekg_drug_sampler.py` | Stratified sampling from `kg.csv` |
| `scripts/egcd_hf_load.py` | Loads `microsoft/biogpt` |
| `dataset/primekg/kg.csv` | Drug–protein slice used by the tests and the BioGPT example |
