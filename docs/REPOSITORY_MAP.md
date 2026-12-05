# REPOSITORY_MAP.md — Directory and Script Map

**Status:** Complete — entry points and script inventory for all checked-in outputs
**Date:** 2026-10-21
**Commit:** `5b40120` (`research/contract-b-b14-and-evaluation`)

---

## Top-Level Directory Inventory

| Path | Contents | Track |
|------|----------|-------|
| `code/nes-llm/` | Clean implementation tree: frozen codec `nf4_anchor_channel.py`, embedding strategies (`sign_strategy_v2.py`, `magnitude_aware_strategy.py`, `lwe_strategy.py`, `split_strategy.py`, `quantization_strategy.py`, `strategy_registry.py`), experiment code, scripts | All |
| `nes-llm/` | Historical project tree: research notes, protocol documents, duplicate codec, experiment scripts, some large datasets | All |
| `expansion_qualification/` | Track C expansion drivers, audit CSV, integrity/regression/utility outputs for SmolLM2, Qwen2.5-1.5B, Pythia, Falcon3 | C |
| `stablelm_qualification/` | Track C StableLM-2-1.6B qualification: roundtrip, detectability, utility, tables, reports | C |
| `results/` | Track A experiment JSON (exp3–exp27), including retained failures | A |
| `evidence/` | Local NF4 checkpoints, held-out neural results, small-capacity supplement, 10-cycle stress test | C |
| `artifacts/` | Frozen closeout evidence, including copied JSON/CSV sources and hashes | All |
| `out/` | Detector outputs and feature exports; large and partially historical | C |
| `cache/` | Mostly cleared local cache. Use `artifacts/closeout_20261016/evidence.json` for copied records | All |
| `fp16_models/` | fp16 source checkpoints for each model (gemma, phi3, pythia, qwen, qwen15, smollm2, mistral, falcon) | All |
| `manuscript_prep/` | Manuscript draft, methods spec, evidence table, claims audit, reproducibility notes | All |
| `docs/` | Documentation added by the readability audit: methods, experiments, repository map, reproduction, verification notes | All |
| `overnight_third_model_prior_art/` | Prior-art review evidence and bibliographies for Gate G | C/B |
| `attempt2/` | Alternative experiment pipelines and intermediate results | All |

---

## `code/nes-llm/` — Script Inventory

| Script | Purpose | Related Exp |
|--------|---------|------------|
| `scripts/run_nf4_anchor_pilot.py` | NF4 anchor embedding/extraction pilot (embed + requantize + extract) | C1, C4 |
| `scripts/contract_b_nf4_b14.py` | B1.4 baseline envelope protocol (MAGIC, envelope, HMAC) | A1, B1 |
| `scripts/seven_method_nf4_pilot.py` | Seven-method corpus protocol (sign/magnitude/qae/lwe/split) | A1–A8, B1–B5 |
| `scripts/contract_b_nf4_requantization.py` | Requantization cycle implementation | C1–C6 |
| `scripts/contract_b_nf4_pruning_attack.py` | Pruning attack simulation | A7 |
| `scripts/contract_b_nf4_payload_eval.py` | Payload capacity evaluation | C4 |
| `scripts/dce_candidate_benchmark.py` | DCE candidate benchmark (toy quantizer) | B2 |
| `scripts/run_packed_nf4_cross_model_detector.py` | Cross-model detector benchmark | B3 |
| `scripts/run_packed_nf4_detector_benchmark.py` | Packed-NF4 detector benchmark | B3 |
| `scripts/run_packed_nf4_method_specific_detector.py` | Method-specific detector evaluation | B3 |
| `scripts/analyze_packed_nf4_paired_features.py` | Paired features analysis (exploratory) | C4 |
| `scripts/audit_packed_nf4_provenance.py` | Provenance audit of packed-NF4 artifacts | C1 |
| `scripts/build_packed_nf4_manifest.py` | Build artifact manifest with hashes | C1 |
| `scripts/create_clean_nf4_control.py` | Build clean NF4 checkpoint from fp16 source | C1 |
| `scripts/smallcap_permutation.py` | Small-capacity permutation test | C4 |

---

## `code/nes-llm/src/embedding/strategies/` — Strategy Reference

| Strategy | File | Mechanism |
|----------|------|-----------|
| `sign_strategy_v2.py` | Sign-based embedding (bit → residual sign) | A1–A8 |
| `magnitude_aware_strategy.py` | Magnitude-aware with per-carrier adaptive margins | A1–A8 |
| `lwe_strategy.py` | LWE-inspired grid/parity embedding | A11, A13, A16, A22 |
| `split_strategy.py` | Sign/parity split dial (fraction configurable) | A18, A20 |
| `quantization_strategy.py` | QAE (quantization-aware embedding) | A17 |
| `strategy_registry.py` | Registry of all strategies + metadata | All |

---

## `expansion_qualification/` — Per-Model Output Directories

| Model Dir | Key Files |
|-----------|-----------|
| `smollm2/` | `clean_nf4_build.json`, `detectability_v1/`, `detectability_v1/block_sparsity.json`, `integrity.json`, `regressions.json`, `roundtrip_stream_v1/summary.json`, `utility_v1/`, `utility_verification.json` |
| `qwen15/` | Same structure as smollm2; Qwen2.5-1.5B |
| `pythia/` | Same structure; Pythia-1.4b |
| `falcon/` | Same structure; Falcon3-1B-Base |

Each model dir also contains `expansion_audit.json`, `gate_matrix.json`, and condition-level records.

---

## `stablelm_qualification/` — Per-Stage Output Directories

| Stage Dir | Key Files |
|-----------|-----------|
| `roundtrip_stream_v1/` | 270 records, `summary.json`; interior_nearest 360/360 exact |
| `detectability_v1/` | `detectability_results.json`, `block_sparsity.json`, AUC tables |
| `utility_v2/` | 6 embedded + clean conditions, `comparisons.json`, `gate_e_reanalysis.json` |
| `tables/` | Publication-ready tables (utility, detectability) |
| `test_stablelm_codec_regressions.py` | 11/11 PASS regression test suite |
| `rt_smoke` / `rt_stream_smoke` | Smoke-test roundtrip pipelines |
| `roundtrip_v1.log` / `roundtrip_v1_ABORTED_DISK/` | Historical runs; preserved, not modified |
| `utility_v1.log` | Earlier utility run (blocked; relaunched as utility_v2) |

---

## `evidence/` — Subdirectories and Key Files

| Subdirectory | Key Files | Track |
|-------------|-----------|-------|
| `ckpt_nf4/` | Clean NF4 checkpoints for 6 models + tinyllama; `codec_sha256` verified per build | C |
| `heldout_neural_v3/` | `heldout_neural_results.json`, `manifest.json`; leave-one-model-out AUCs | C5 |
| `smallcap_extended_v1/` | `manifest.json`, `supplement_results.json`, `effect_sizes.json`, `block_sparsity.json`, `features.npz` | C4 |
| `heldout_neural_v2/` | Earlier version (v2 defective; v3 fixed class imbalance) | C5 |
| `requant_10cycle/` | 10-cycle stress test observations (`observations.jsonl`); 264/264 exact per model | C5 |
| `dce_evaluation/` | QSE/DCE evaluation scripts and results | B1–B3 |

---

## `artifacts/` — Closeout Evidence

| File | Contents |
|------|----------|
| `closeout_20261016/evidence.json` | 296 source records with sha256, json/csv metadata; method-specific detector reports |
| `closeout_20261016/claims.txt` | 152-claim audit log verifying existing claim set |
| `closeout_20261016/consistency.txt` | Cross-check of artifact hashes and model IDs |
| `closeout_20261016/review.json` | High-level review summary |
| `closeout_20261016/full.txt` | Full text of closeout artifacts |
| `closeout_20261016/utility.txt` | Utility evidence summary |
| `FROZEN_ALL_HASHES_v2.txt` | Versioned manifest: 265 raw artifacts + 5 narrative docs, external checksum |
| `FROZEN_ALL_HASHES_v2.txt.sha256` | External checksum of v2 manifest |
| `FROZEN_ALL_HASHES.txt` | Original manifest: 271 hashed paths + 3 annotation lines; self-hash mismatch documented |

---

## `docs/` — Documentation Map

| File | Purpose |
|------|---------|
| `METHODS.md` | Track C specification, Track A method definitions, Track B receiver contracts |
| `EXPERIMENTS.md` | Full experiment index with scopes, metrics, sources, and claim boundaries |
| `REPOSITORY_MAP.md` | Directory and script map; where each result lives |
| `REPRODUCTION.md` | Environment, pinned models, commands, expected outputs, blockers |
| `VERIFICATION.md` | Recompute headline metrics; documentation inconsistencies found during the audit |
| `README_FULL.md` | Archived pre-audit README, preserved verbatim |
| `figures/methodology.mmd` | Mermaid flowchart with Track C, A, B lanes |

---

## Key Cross-References

- **Frozen codec:** `code/nes-llm/src/experiments/nf4_anchor_channel.py` (SHA-256: `07ce008dcabebb7ac0d4fa10c88251bf10dc9f2a7ae27dfc79bf23b8cd75b764`)
- **Manifests:** `FROZEN_ALL_HASHES.txt` (self-hash mismatch + 5 changed narrative docs, documented, not repaired), `FROZEN_ALL_HASHES_v2.txt` (270 entries: 265 raw + 5 narrative; external checksum)
- **Model revisions:** Pinned in `manuscript_prep/REPRODUCIBILITY.md` and per-experiment JSON headers
- **Track separation:** Track C (`interior_nearest`), Track A (five residual methods), Track B (QSE/DCE) — metrics and claims never pooled across tracks
- **Gate G (novelty):** PARTIAL — NID 2016 / CNV-QIM 2008 overlap; FreMark 2025 closest cousin (paywalled); Li 2023 and Guo 2025 related but not closest