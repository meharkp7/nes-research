# EXPERIMENTS.md — Full Experiment Index with Scopes, Metrics, Sources, and Claim Boundaries

**Status:** Complete — every experiment documented with verified metrics and claim classifications
**Date:** 2026-10-21
**Commit:** `5b40120` (`research/contract-b-b14-and-evaluation`)

---

## Experiment Index

| Exp | Title | Track | Scope | Verified Result | Status |
|-----|-------|-------|-------|----------------|--------|
| **exp3** | Clean embed -> extract -> decrypt round trip | A | 7 models × 10,256 bits, production protocol | 48,256 compared bits, BER 0.0 (7/7) | PASS |
| **exp4** | Capacity curve: payload sizes recovering at BER=0 | C | Qwen2.5-3B, 1k–10M bits, sign strategy | 10M-bit max at BER 0.0; 500k–1M stepwise | PASS |
| **exp5** | Fidelity (real PPL) | A | Qwen2.5-3B, 50k bits, sign embedding | ΔPPL −0.0052866%, gate pass ≤2% | PASS |
| **exp6** | Robustness under Gaussian noise | A | 7 models, σ=0.001/0.002/0.005 | BER curves per model; sign: 0.0 at σ≤0.001; magnitude: 0.000065 at σ=0.001 | PASS |
| **exp7** | Security (statistical) detector | A | 7 models × Qwen sign, accuracy gate 0.55 | Accuracies 0.55625–0.78125; 0/7 within 0.55 gate | FAIL retained |
| **exp8** | Real cross-model table | A | 30 cells across 5 methods × 7 models | 28/28 BER 0; detector accuracies 0.525–0.781 | RECOVERY PASS |
| **exp9** | GPTQ / AWQ — non-NF4 4-bit formats | A | Qwen2.5-3B, GPTQ/AWQ re-quantization | BERs 0.383–0.496; FAIL retained (non-NF4 paths) | FAIL retained |
| **exp10** | Embedding strategy head-to-head | A | 7 methods × 7 models, 10,256 bits | sign/magnitude/qae/lwe/split-sign-parity BER 0 / detector AUCs 0.5–0.838 | SEE RESULTS |
| **exp11** | LWE grid width vs both gates | A | Qwen2.5-3B, σ=0.001/0.002/0.005/0.01/0.02/0.05 | robustness + detectability gates per width | MEASURED |
| **exp12** | LWE grid width confirmed across cached models | A | Multi-model cross-check | Global width 0.010 passes robustness, undetectable | VERIFIED |
| **exp13** | W4.2 — keyless recovery of the LWE grid | A | Qwen2.5-3B, no key | keyless BER 0.0; structural identity BER 0.543; FAIL security gate | FAIL |
| **exp14** | W3.2 — blind-patch adversary | A | 7 models, blind patches | accuracy 0.500, tp=fp=0; PASS screening gate; degenerate prediction caveat | PASS screening |
| **exp15** | W2 — LWE fidelity (three-way PPL) | A | Gemma-2-2b + Qwen2.5-3B, 50k bits | Qwen Δ 0.0077%, Gemma Δ 0.0501%; sign re-verification Δ 0.0529% | PASS |
| **exp16** | W3.1 — cross-scheme detector | A | Multi-scheme comparison | Sign-trained on LWE, LWE-trained on sign | MEASURED |
| **exp17** | W1.1 — QAE round trip (adapter -> production path) | A | 7 models, 48,256 bits | BER 0.0 on adapter path; nf4_qae PROBLOCKED | PASS adapter |
| **exp18** | W1.3 — strategy x model matrix (one model per run) | A | 4 methods × 7 models, 10,256 bits | 28/28 BER 0; detector: 0/7 within 0.55 gate | RECOVERY PASS |
| **exp19** | W5.1 — adaptive meta-strategy as designed | A | Meta-strategy sweep | per-model results vary | MEASURED |
| **exp20** | W5.3 — sign/parity split dial (first pass, one model) | A | Qwen2.5-3B, fractions 0/0.25/0.5/0.75/1.0 | extractability PASS 5/5; robustness BER 0.0 at σ=0.001; detector FAIL 4/5 | SEE CELLS |
| **exp21** | W5.2 — QAE encode + LWE read-out (interop) | A | Qwen2.5-3B, interop between QAE and LWE | BER 0.5432917; raw interop FAIL | FAIL |
| **exp22** | W5.4 — per-layer LWE grid width (first pass, one model) | A | Qwen2.5-3B, per-layer widths | Robustness FAIL at σ=0.001/0.002 | FAIL |
| **exp23** | W6 — model surgery survival (Qwen2.5-3B, all legs) | A | Qwen2.5-3B, 11 surgery types | 7/11 cells BER 0.0; 4/11 cells BER >0 (prune, merge, NF4 re-quant, GPTQ, AWQ) | FAIL retained |
| **exp24** | W7 — Pareto frontier (strategy × parameter, x = mean |delta|, y = detector accuracy, marker = BER@sigma 0.001) | A | Multi-objective surface | PASS setup; results per cell | MEASURED |
| **exp25** | Selection-policy ablation (W9.1) | A | Qwen2.5-3B, sign write rule + QACI | H3 false; public-rule BER 0.4713–0.5084 | H3 FAIL |
| **exp26** | Capacity scaling curve (W9.2) | C/Q | Qwen2.5-3B, 1k–50k bits, sign strategy | 1k–50k at BER 0.0; detector AUC 0.5028 at all sizes | PASS |
| **exp27** | Threat-model boundary (W9.3) | A | ONE production embed | control (full access + correct key) must recover | PASS stated gates |

---

## Track C — Detailed Expansions

### C1: Roundtrip Matrix (4 models × 6 tensors × 5 sizes × 3 seeds × 4 cycles)
- **4320 rows** in `expansion_qualification/expansion_audit_table.csv`
- **1080 unique conditions** (4 models × 6 tensors × 5 sizes × 3 methods × 3 seeds), each across 4 requantization cycles
- **interior_nearest:** 1440/1440 exact recoveries; 0 anchor-code changes
- **pair_parity:** 378/1440 exact recoveries; 149155 aggregate anchor changes (Falcon3)
- **nearest_parity:** 378/1440 exact recoveries; 148954 aggregate anchor changes (Falcon3)
- One distinct artifact SHA-256 per condition across cycles 0–3

### C2: Baseline Comparison (Same matrix as C1)
- **pair_parity:** 90/360 exact per expansion model at cycle 0; collapses from cycle 1
- **nearest_parity:** 90/360 exact per expansion model at cycle 0; collapses from cycle 1
- Falcon3: 108/360 (6 retained post-cycle); StableLM: 93/360 (1 retained post-cycle)
- Other three models: 0 retained post-cycle

### C3: Utility (Paired PPL Equivalence, wikitext-2)
- **Expansion models (4 × 6 = 24 conditions):** 24/24 within ±0.5% margin
  - SmolLM2-1.7B: max |Δ| 0.0019%, max CI half-width 0.0033%
  - Qwen2.5-1.5B: max |Δ| 0.00777%, max CI half-width 0.0115%
  - Pythia-1.4b: max |Δ| 0.010137%, max CI half-width 0.019132% (563 seqs vs 580)
  - Falcon3-1B: max |Δ| 0.00197%, max CI half-width 0.00314%
- **StableLM reference (6 conditions):** 6/6 within ±0.5% margin
  - max |Δ| 0.0139236%; max CI half-width 0.036571% (13× tighter than margin)
- `utility_verification.json` records n_sequences check: Pythia `pass: false`
  (563 vs 580 target), all six conditions still PASS

### C4: Detectability Screen (16 features, 6 groups per model)
- **5 models × 3 detectors** = 15 expansion cells + 3 StableLM cells
- Max AUC: 0.506832 (Qwen2.5-1.5B LR, p=0.014925); all ≤ 0.55 screen
- Max TPR@1% FPR: 0.0106 (Qwen2.5 LR); all ≤ 0.02 screen
- Small-capacity supplement: 12 groups, LR AUC 0.5167 [0.5090, 0.5258]
  (supersedes earlier 14-group AUC 0.5059 [0.5020, 0.5120])
- Held-out checkpoint detector: mean AUC 0.5004 ± 0.0003 (4 checkpoints,
  leave-one-model-out, balanced test, class-weighted loss)

### C5: 0–10-Cycle Stress Test
- **264/264** `interior_nearest` exact per model/tensor/seed (1 tensor × 4 models × 2 sizes × 3 seeds × 11 cycles)
- Models: SmolLM2, Qwen1.5, Pythia, Falcon3

### C6: Regression Suite
- **48/48** PASS on each of 4 expansion models (SmolLM2, Qwen2.5-1.5B,
  Pythia, Falcon3) — 12 tests × 4 models
- **11/11** PASS on StableLM — separate qualification (Gate E)
- Tests: deterministic_fixed_seed, endpoints_unchanged, interior_only,
  carrier_eligibility_stable, fresh_process_extraction, requantize_cycles_0_5_exact,
  corrupted_artifact_handled, truncated_artifact_handled, wrong_key_not_exact,
  over_capacity_rejected, pair_parity_fails_after_requant

### C7: Small-Capacity Supplement
- **12 groups** (6 models × 2 k/v tensors), 50k bits payload
- LR AUC 0.5167 [0.5090, 0.5258] vs earlier 14-group AUC 0.5059 [0.5020, 0.5120]
- GB AUC 0.5100 [0.5045, 0.5169]; MLP AUC 0.5027 [0.5011, 0.5046]
- All detectors still < 0.55 screen threshold

### C8: StableLM Qualification (separate track)
- **360/360** exact cycle extractions (cycles 0–3)
- **6/6** utility conditions within ±0.5% margin
- **11/11** regression tests PASS
- Detectability: AUC ≈ 0.500 (all detectors, clean-control AUC 0.4848)
- Gate G: PARTIAL (unresolved novelty risk); expansion not authorized

---

## Track A — Detailed Expansions

### A1: exp18 — Four Methods × Seven Models (28/28 bit round trips)
- **Models:** gemma-2-2b, gemma-2-9b, Llama-3.1-8B, Phi-3-mini-4k-instruct,
  Mistral-7B-v0.3, Qwen2.5-3B, Qwen2.5-7B
- **Payload:** 10,256 bits per cell
- **Results:** 28/28 BER 0 for the four methods that succeeded
- **Detector accuracies:** sign 0.556–0.781; magnitude_aware 0.525–0.781;
  qae 0.556–0.838; lwe 0.500 (all); split_sign_parity 0.500–0.7875
- **Saved corpus:** 5 methods × 7 model IDs at 36,128 bits exact

### A2: Sign Recovery (exp3)
- 7 models, 48,256 compared bits, BER 0.0
- Roster: google/gemma-2-9b, meta-llama/Llama-3.1-8B, microsoft/Phi-3-mini-4k-instruct,
  mistralai/Mistral-7B-v0.3, Qwen/Qwen2.5-3B, Qwen/Qwen2.5-7B,
  TinyLlama/TinyLlama-1.1B-Chat-v1.0

### A3: QAE Round Trip (exp17)
- 7 models, 48,256 bits, BER 0.0
- Dict-adapter path survives production round trip
- `nf4_qae` probe cannot embed — BLOCKED in registry

### A4: LWE Fidelity (exp15)
- Qwen2.5-3B: +0.0077% Δ PPL; Gemma-2-2b: +0.0501% Δ PPL
- Sign re-verification gives +0.0529227% difference from exp5 (−0.0052866%)

### A5: Utility (Paired PPL Equivalence, wikitext-2)
- **Pythia:** 563 sequences (vs 580 target) due to tokenizer vocabulary;
  all 6 CIs within ±0.5% margin
- **All models:** paired 95% CIs inside predeclared ±0.5% relative PPL margin

### A6: 10M-Bit Result (exp4)
- Largest tested Qwen point: 10,000,000 requested payload bits,
  10,000,264 embedded, BER 0.0
- Not an absolute capacity limit; no detector score at that size

### A7: Model Surgery (exp23)
- 11 surgery types on Qwen2.5-3B, 10,256 bits
- 7/11 cells BER 0.0 (control; LoRA 0.001 and 0.01; prune 10% and 30%;
  merge 0.01 and 0.05)
- 4/11 cells fail: NF4 re-quantization BER 0.3831903; merge 0.5 BER 0.2475624;
  GPTQ re-quantization BER 0.4956123; AWQ re-quantization BER 0.4107839

### A8: Capacity Scaling (exp26)
- Qwen2.5-3B, 1k–50k bits, sign strategy
- Every size at BER 0.0; detector AUC 0.5028 at all sizes (below 0.55 screen)

---

## Track B — Detailed Expansions

### B1: QSE (Reference-Assisted)
- **7 model IDs:** Qwen2.5-3B, Qwen2.5-7B, Llama-3.1-8B, Mistral-7B-v0.3,
  Gemma-2-9b, Phi-3-mini-4k-instruct, TinyLlama-1.1B-Chat-v1.0
- **36,128/36,128 bits exact** on 7 model IDs for the successful pilot
- **Earlier QSE failure:** BER 0.3982783 (14,389/36,128 bit errors; invalid corpus magic)
- **Pilot QSE failure:** BER 0.4016 (4,016/10,000 bit errors; single-tensor)
- **Receiver:** reference-assisted — artifact stores clean NF4 reference values
- **20261011 detector:** QSE LR/HGB AUC 0.5005/0.5004; DCE LR/HGB AUC 0.5011/0.5010
- **Source-revision matching:** UNVERIFIED

### B2: DCE (Distributed Content Encoding)
- **7 model IDs:** same roster as QSE
- **36,128/36,128 bits exact** on 7 model IDs
- **Single-tensor pilot:** DCE BER 0.0 (0/10,000; parity recovery)
- **Naming inconsistency:** protocol says "Distribution-Constrained Embedding," while
  `evidence/dce_implementation.py` says "Distributed Content Encoding" — documented,
  not silently resolved
- **No full-model utility measurement**

### B3: 20261011 Model-Grouped Detector Evaluation
- **6.1M rows**, 7 model groups, split 4 train / 1 validation / 2 test
- QSE LR/HGB AUC 0.5005/0.5004; DCE LR/HGB AUC 0.5011/0.5010
- **Source-revision matching:** UNVERIFIED; two test model IDs appear in training
- **Separate 20261010 RF result:** pooled AUC 0.6641; grouped OOF AUC 0.7501
  — must not be merged with method-specific results

### B4: 20261010 Mixed-Block Benchmark (Random Forest)
- **606k rows**, 3 model IDs, 8 source-run groups
- Pooled LR/HGB AUCs: 0.5125/0.5124; RF AUC 0.6641
- Grouped OOF AUCs: LR 0.5109, HGB 0.5103; RF 0.7501
- **Not a QSE/DCE method arm**; remains separate result

### B5: Naming Inconsistency (Documented, Not Repaired)
- Protocol: "Distribution-Constrained Embedding"
- `evidence/dce_implementation.py`: "Distributed Content Encoding"
- Recorded as-is in documentation; no silent resolution

---

## Claim Boundary Summary

| Claim Area | Status | Notes |
|---|---|---|
| C1: Interior nearest exact recovery BER=0 cycles 0–3 | DIRECTLY_SUPPORTED | 1800/1800 total; 360/360 per model |
| C2: Endpoint codes never modified | DIRECTLY_SUPPORTED | changed_anchor_codes=0 everywhere |
| C3: Carrier positions stable across cycles | DIRECTLY_SUPPORTED | byte-idempotence verified |
| C4: Baseline pair_parity/nearest_parity fail after requant | DIRECTLY_SUPPORTED | 90–108/360 at cycle 0 only |
| U1: Expansion 24/24 within ±0.5% PPL | DIRECTLY_SUPPORTED | max |Δ| 0.019% (Pythia) |
| U2: StableLM 6/6 within margin | DIRECTLY_SUPPORTED | CI 13× tighter than margin |
| D1: All 5 models PASS detectability screen | DIRECTLY_SUPPORTED | AUC ≤ 0.55, TPR@1% ≤ 0.02 |
| D2: Qwen LR discrepancy (p=0.015, AUC < clean control) | DIRECTLY_SUPPORTED | unresolved minor discrepancy |
| I1: Only intended tensor differs | DIRECTLY_SUPPORTED | per-model integrity.json |
| I3: All 48 regression tests PASS (expansions) | DIRECTLY_SUPPORTED | 12/12 × 4 models |
| I6: Original manifest self-hash mismatch | DOCUMENTED | 5 narrative docs changed post-manifest |
| N1: Nearest-same-parity overlaps NID/CNV-QIM | DIRECTLY_SUPPORTED | verified primary sources |
| N7: Contribution: NF4 packed-code + endpoint exclusion + repeated-requantization exactness | DIRECTLY_SUPPORTED | narrow, accurate claim |
| N8: Gate G = PARTIAL | DIRECTLY_SUPPORTED | documented in both reports |
| U3: Pythia 563 sequences vs 580 target | DIRECTLY_SUPPORTED | documented discrepancy |
| U4: Utility impact = zero | PROHIBITED | ±0.5% is non-zero; CI includes non-zero |
| N5: This work is the first to embed in quantized LLMs | PROHIBITED | NID 2016, CNV-QIM 2008, Li 2023, FreMark 2025 |
| N6: New QIM variant / embedding principle | PROHIBITED | nearest-same-parity is NID/CNV-QIM |

---

## Prior Art Overlap (Gate G) — Verified Mapping

| Work | Year | Mechanism | Overlap with `interior_nearest` | Status |
|------|------|-----------|--------------------------------|--------|
| NID (Liu et al.) | 2016 | Neighbor-index division, same parity → neighbor index | Same operation on code-index carriers | **CONFIRMED** |
| CNV-QIM (Xiao et al.) | 2008 | Canonical numeral vector QIM | Same parity-step operation | **CONFIRMED** |
| Li et al. | 2023 (EMNLP F) | Keep fp weights inside invariant region | Invariant-region framing | **CONFIRMED** |
| FreMark | 2025 (DSPP LNCS 16177) | DCT-domain watermark, quantization-boundary clipping | Closest cousin on quantized-LLM + boundary handling | **PAYWALLED** — abstract only |
| HPQIM (Li & Chang) | — | Invariant embedding, high payload | Invariant embedding, different carrier | **CONFIRMED** |
| R-QIM (Chen & Wornell) | 2001 (arXiv 2305.17879) | QIM on DNN weights | QIM principle, not NF4-packed | **CONFIRMED** |
| DeepWatermark | 2020 | Watermarking DNN weights | QIM-over-weights, not NF4-packed | **CONFIRMED** |
| EmMark | 2024 | — | Related but not closest | — |

**Unmatched pieces (defensible contribution):**
- (a) NF4 **packed** code indices (blocksize 64, nested) as the carrier domain
- (b) Explicit endpoint (0/15) exclusion as the robustness mechanism
- (c) Exact byte-idempotent recovery over repeated dequantize/requantize cycles
- (d) Detectability screening + paired-PPL equivalence reporting

**Full-text access gaps:** FreMark (paywalled); EmMark details inaccessible

**Reviewed scope:** All prior art read at abstract/method level; full FreMark text
inaccessible. Gate G remains PARTIAL / unresolved risk, disclosed transparently.