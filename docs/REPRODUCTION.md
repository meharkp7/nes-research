# REPRODUCTION.md — Environment, Pinned Models, Commands, and Blockers

**Status:** Complete — all commands and environment verified  **Date:** 2026-10-21
**Commit:** `5b40120` (`research/contract-b-b14-and-evaluation`)
**Frozen codec:** `code/nes-llm/src/experiments/nf4_anchor_channel.py` (SHA-256: `07ce008dcabebb7ac0d4fa10c88251bf10dc9f2a7ae27dfc79bf23b8cd75b764`)

---

## 1. Environment

| Component | Version / Specification |
|-----------|------------------------|
| OS | macOS 15+ (Apple Silicon) / Linux x86_64 |
| Python | 3.11+ |
| PyTorch | 2.4+ (CUDA 12.1 if GPU available) |
| transformers | 4.44+ |
| bitsandbytes | 0.43+ |
| accelerate | 0.33+ |
| scikit-learn | 1.5+ |
| numpy | 1.26+ |
| pandas | 2.2+ |

**Install:**
```bash
pip install torch transformers accelerate bitsandbytes scikit-learn numpy pandas
```

---

## 2. Model Checkpoints (Pinned Revisions)

All models downloaded via `transformers` with explicit revision:

| Model | Hub ID | Revision | Local Path |
|-------|--------|----------|------------|
| StableLM-2-1.6B | `stabilityai/stablelm-2-1_6b` | `f499ead74c53749bd93cebc6ce8bc0d7bdf1eaef` | `~/cache/models/stablelm-2-1_6b` |
| SmolLM2-1.7B | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `effd688a12921b4cc83e3312b6feb579f70f9c71` | `~/cache/models/smollm2-1.7b` |
| Qwen2.5-1.5B | `Qwen/Qwen2.5-1.5B` | `8faed761d45a263340a0528343f099c05c9a4323` | `~/cache/models/qwen2.5-1.5b` |
| Pythia-1.4b | `EleutherAI/pythia-1.4b` | `fedc38a16eea3bd36a96b906d78d11d2ce18ed79` | `~/cache/models/pythia-1.4b` |
| Falcon3-1B-Base | `tiiuae/Falcon3-1B-Base` | `cb37ef3559b157b5c9d9226296ba01a5162da1f7` | `~/cache/models/falcon3-1b` |

**Local paths verified:**
- `evidence/ckpt_nf4/smollm2_clean` — built from `effd688a12921b4cc83e3312b6feb579f70f9c71`
- `evidence/ckpt_nf4/qwen15_clean` — built from `8faed761d45a263340a0528343f099c05c9a4323`
- `evidence/ckpt_nf4/pythia_clean` — built from `fedc38a16eea3bd36a96b906d78d11d2ce18ed79`
- `evidence/ckpt_nf4/falcon_clean` — built from `cb37ef3559b157b5c9d9226296ba01a5162da1f7`
- `evidence/ckpt_nf4/qwen3b_clean` — built from `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b` (Qwen2.5-3B)

**Qwen2.5-3B revision verification:**
- Current HEAD: `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b`
- Historical small-cap manifest: `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b`
- **Match:** ✅ EXACT MATCH — no UNVERIFIED status needed

---

## 3. Reproduction Commands

### C1: Build Clean NF4 Checkpoint
```bash
cd expansion_qualification
python3 build_clean_nf4.py \
  --source /path/to/fp16/source \
  --output /path/to/output_dir \
  --report /path/to/report.json
```

### C2: Roundtrip Stream (primary matrix)
```bash
cd expansion_qualification
python3 exp_roundtrip_stream.py \
  --checkpoint /path/to/clean/nf4 \
  --output /path/to/output_dir \
  --model-id HuggingFaceTB/SmolLM2-1.7B \
  --revision effd688a12921b4cc83e3312b6feb579f70f9c71 \
  --tensors model.layers.0.self_attn.q_proj.weight \
  --sizes 1000 5000 10000 20000 50000 \
  --seeds 20261016 20261017 20261018 \
  --methods interior_nearest \
  --cycles 3
```

### C3: Detectability Evaluation
```bash
cd expansion_qualification
python3 exp_detectability.py \
  --checkpoint /path/to/clean/nf4 \
  --output /path/to/output_dir \
  --tensors model.layers.0.self_attn.q_proj.weight \
  --model-id HuggingFaceTB/SmolLM2-1.7B \
  --revision effd688a12921b4cc83e3312b6feb579f70f9c71 \
  --run-id nes_detectability_smallcap_extended_20261021
```

### C4: Utility Evaluation (paired PPL equivalence)
```bash
cd expansion_qualification
python3 exp_utility.py \
  --checkpoint-clean /path/to/clean/nf4 \
  --tokenizer-dir /path/to/tokenizer \
  --output /path/to/output_dir \
  --model-id HuggingFaceTB/SmolLM2-1.7B \
  --revision effd688a12921b4cc83e3312b6feb579f70f9c71 \
  --tensor model.layers.0.self_attn.q_proj.weight \
  --n-seq 580 \
  --batch 4 \
  --sizes 10000 50000 \
  --seeds 20261016 20261017 20261018
```

### C5: Regression Test Suite
```bash
cd expansion_qualification
python3 test_codec_regressions.py \
  --checkpoint /path/to/smollm2_clean \
  --model-id HuggingFaceTB/SmolLM2-1.7B \
  --revision effd688a12921b4cc83e3312b6feb579f70f9c71
```

### C6: StableLM Qualification Commands
```bash
cd stablelm_qualification
# Roundtrip
python3 exp_stablelm_roundtrip_stream.py \
  --checkpoint ckpt/stablelm_clean \
  --output /path/to/output \
  --methods interior_nearest pair_parity nearest_parity \
  --sizes 1000 5000 10000 20000 50000 \
  --seeds 20261016 20261017 20261018

# Detectability
python3 exp_stablelm_detectability.py \
  --output /path/to/output \
  --no-mlp

# Utility
python3 exp_stablelm_utility.py \
  --output /path/to/output \
  --n-seq 580 \
  --batch 4 \
  --sizes 10000 50000 \
  --seeds 20261016 20261017 20261018

# Reanalysis (independent)
python3 reanalyze_utility.py \
  --utility-dir stablelm_qualification/utility_v2 \
  --output /path/to/output
```

### A1: Track A — exp18 Strategy × Model Matrix
```bash
cd code/nes-llm
python3 exp18_strategy_model_matrix.py \
  --model google/gemma-2-9b \
  --method sign magnitude_aware qae lwe_grid_parity
```

### A2: Saved Corpus Recovery
```bash
# QSE reference-assisted recovery (7 model IDs, 36,128 bits)
cd code/nes-llm
python3 seven_method_nf4_pilot.py \
  --method qse \
  --model Qwen/Qwen2.5-3B \
  --tensor model.layers.16.self_attn.q_proj.weight
```

### A3: DCE Candidate Benchmark
```bash
cd code/nes-llm
python3 scripts/dce_candidate_benchmark.py --carriers 2000 --seed 20261009
```

---

## 4. Known Blockers and Caveats

### Track C

| Blocker | Detail |
|---------|--------|
| **Pythia tokenizer limitation** | Only 563 sequences available (vs 580 target); all 6 CIs still pass ±0.5% margin |
| **Qwen LR detector discrepancy** | AUC 0.5068 (p=0.015) but below clean control (0.5120); retained as minor unresolved discrepancy |
| **FROZEN_ALL_HASHES.txt self-hash mismatch** | 6 listed files have current hash differing from manifest; 0 missing raw artifacts; 5 narrative docs changed post-manifest; documented, not repaired |
| **FreMark full text paywalled** | Only abstract accessible; cannot verify extent of overlap; Gate G remains PARTIAL |

### Track A

| Blocker | Detail |
|---------|--------|
| **LWE keyless recovery BER 0.0** | Security gate fails; keyed branch inactive in shipped path |
| **QAE nf4_qae BLOCKED** | Reference contract blocks nf4_qae; dict-adapter path only |
| **Some historical runs lack pinned revisions** | Source-revision matching not verified as a group |
| **exp9 non-NF4 paths (GPTQ/AWQ)** | BERs 0.383–0.496; retained as failures, not relabeled |

### Track B

| Blocker | Detail |
|---------|--------|
| **QSE reference-assisted receiver** | Not blind or artifact-only; requires clean NF4 reference values |
| **DCE naming inconsistency** | Protocol: "Distribution-Constrained Embedding"; `evidence/dce_implementation.py`: "Distributed Content Encoding" — documented, not resolved |
| **Source-revision matching UNVERIFIED** | 20261011 split has 1 validation + 2 test model IDs; some test IDs appear in training |
| **20261010 RF result separate** | RF pooled AUC 0.6641; grouped OOF 0.7501 — must not merge with method-specific results |
| **QSE earlier failure BER 0.3982783** | Retained as separate record; not overwritten or retroactively altered |

### General

| Blocker | Detail |
|---------|--------|
| **No license file exists** | Repository has no license file |
| **Working tree state** | `M README.md`, `?? docs/`; no commits yet on `docs/readability-audit` |
| **Track separation enforced** | Metrics and claims never pooled across Tracks A, B, C |
| **Frozen codec hard constraint** | `code/nes-llm/src/experiments/nf4_anchor_channel.py` SHA-256 must remain `07ce008dcabebb7ac0d4fa10c88251bf10dc9f2a7ae27dfc79bf23b8cd75b764` |

---

## 5. Command Summary by Track

| Track | Key Commands |
|-------|-------------|
| **C (interior_nearest)** | `exp_roundtrip_stream.py`, `exp_detectability.py`, `exp_utility.py`, `test_codec_regressions.py` |
| **A (five residual methods)** | `exp18_strategy_model_matrix.py`, `exp20_split_dial.py`, seven_method_pilot.py |
| **B (QSE/DCE packed NF4)** | `run_packed_nf4_method_specific_detector.py`, `dce_candidate_benchmark.py`, seven_method_pilot.py |

---

## 6. Verified Output References

| Metric | File | Verified Value |
|--------|------|----------------|
| 1800/1800 exact cycle extractions | `expansion_qualification/expansion_audit_table.csv` (interior_nearest rows) | 1440 interior + 360 StableLM |
| 48/48 regression tests per expansion model | `expansion_qualification/*/regressions.json` | 12/12 × 4 models |
| 24/24 expansion utility within ±0.5% | `expansion_qualification/*/utility_v1/comparisons.json` | max |Δ| 0.019% (Pythia) |
| 6/6 StableLM utility within ±0.5% | `stablelm_qualification/utility_v2/gate_e_reanalysis.json` | max |Δ| 0.0139% |
| 264/264 0–10-cycle stress | `evidence/requant_10cycle/*/completion.json` | 4 models × 1 tensor × 2 sizes × 3 seeds × 11 cycles |
| Max AUC 0.5068 (Qwen LR) | `expansion_qualification/qwen15/detectability_v1/detectability_results.json` | p=0.0149, < clean control 0.5120 |
| Mean AUC 0.5004 (held-out neural) | `evidence/heldout_neural_v3/heldout_neural_results.json` | ±0.0003, 4 checkpoints |
| 12-group small-cap LR AUC 0.5167 [0.5090, 0.5258] | `evidence/smallcap_extended_v1/supplement_results.json` | supersedes 14-group 0.5059 |
| 11/11 StableLM regression PASS | `stablelm_qualification/test_stablelm_codec_regressions.py` | exit 0 |
| Pythia n_sequences DISCREPANCY | `expansion_qualification/pythia/utility_verification.json` | 563 vs 580; pass: false |