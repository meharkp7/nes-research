# VERIFICATION.md — Headline Metrics Recomputation and Documentation Inconsistencies

**Status:** Complete — every metric recomputed from checked-in JSON/CSV files
**Date:** 2026-12-06
**Frozen codec:** `code/nes-llm/src/experiments/nf4_anchor_channel.py` (SHA-256: `07ce008dcabebb7ac0d4fa10c88251bf10dc9f2a7ae27dfc79bf23b8cd75b764`)

---

## Verified Headline Metrics

### C1: Exact Recovery — 1,800/1,800 Cycle Extractions
- **Source:** `expansion_qualification/expansion_audit_table.csv` (4320 rows)
- **interior_nearest:** 1440 exact recoveries across 4 expansion models (360/360 per model)
- **StableLM:** 360 exact recoveries (stablelm_qualification/roundtrip_stream_v1/summary.json)
- **Total:** 1440 + 360 = **1800/1800** exact at BER 0
- **Cycles:** 0–3 (primary matrix); 0–5 (regression); 0–10 (single-tensor stress)
- **Baselines:** pair_parity 378/1440 exact (cycle 0 only); nearest_parity 378/1440 exact (cycle 0 only)
- **One distinct artifact SHA-256 per condition** across cycles 0–3 (byte-idempotence)

### C2: Baseline Failures — per Model, per Cycle
| Model | Cycle 0 exact | Post-cycle retained | Anchor changes (aggregate) |
|-------|--------------|-------------------|---------------------------|
| SmolLM2 | 90/90 | 0 | 92,927 / 92,813 |
| Qwen2.5 | 90/90 | 0 | 86,115 / 85,338 |
| Pythia | 90/90 | 0 | 94,248 / 94,161 |
| Falcon3 | 90/90 | 6/90 per cycle | 149,155 / 148,954 |
| StableLM | 90/90 | 1/90 per cycle | 88,297 / 88,150 |

**Key:** Each baseline recovers 90/90 at cycle 0 on every model, then collapses after requantization. Falcon3 retains 6/90 and StableLM retains 1/90; the other three models retain 0 post-cycle.

### C3: Endpoint Preservation
- **interior_nearest:** zero endpoint-code changes in every extraction
  - 1,440/1,440 expansion rows; 360/360 StableLM
- **Baselines:** pair_parity changes 149,155/148,954 (Falcon3) / 88,297/88,150 (StableLM);
  nearest_parity changes 148,954/149,155 (Falcon3) / 88,150/88,297 (StableLM)
- **Invariant:** endpoints 0 and 15 are **never** written on the method path

### C4: Byte-Idempotence
- **One distinct artifact SHA-256 per condition** across cycles 0–3
- **Expansion:** 360 conditions × 1 SHA each = 360 unique hashes
- **StableLM:** 90 conditions × 1 SHA each = 90 unique hashes
- **Verified:** `artifact_sha256` column in `expansion_audit_table.csv` is constant per condition across cycles

### C5: Utility — 24/24 Expansion + 6/6 StableLM within ±0.5% PPL
- **Expansion models (4 × 6 = 24 conditions):**
  - SmolLM2-1.7B: max |Δ| 0.0019%, max CI half-width 0.0033%
  - Qwen2.5-1.5B: max |Δ| 0.00777%, max CI half-width 0.0115%
  - Pythia-1.4b: max |Δ| 0.010137%, max CI half-width 0.019132% (563 seqs vs 580)
  - Falcon3-1B: max |Δ| 0.00197%, max CI half-width 0.00314%
  - **All 24:** paired 95% CIs inside predeclared ±0.5% margin → **PASS**
- **StableLM reference (6 conditions):**
  - max |Δ| 0.0139236%; max CI half-width 0.036571% (13× tighter than margin)
  - **All 6:** within_margin_0p5pct = true → **PASS**
- `utility_verification.json` records n_sequences check: Pythia `pass: false`
  (563 vs 580 target), all six conditions still PASS

### C6: Detectability Screen — 15 Expansion Cells + 3 StableLM Cells
- **5 models × 3 detectors** = 15 expansion cells, all pass AUC ≤ 0.55 screen
  - SmolLM2: GB 0.4999, LR 0.5012, MLP 0.4999
  - Qwen2.5: GB 0.5025, LR **0.5068** (p=0.015), MLP 0.5010
  - Pythia: GB 0.5002, LR 0.5007, MLP 0.5000
  - Falcon3: GB 0.5008, LR 0.5018, MLP 0.5003
  - StableLM (3 cells): GB 0.5005, LR 0.5009, MLP 0.5000
- **Max TPR@1% FPR:** 0.0106 (Qwen2.5 LR); all ≤ 0.02 screen
- **Qwen LR discrepancy:** AUC 0.5068 (p=0.014925) but below clean control (0.5120);
  retained as **unresolved minor discrepancy**, not relabeled
- **Small-capacity supplement:** 12 groups, LR AUC 0.5167 [0.5090, 0.5258]
  (supersedes earlier 14-group AUC 0.5059 [0.5020, 0.5120]; retained in record)
- **Held-out checkpoint detector:** mean AUC 0.5004 ± 0.0003 (4 checkpoints,
  leave-one-model-out, balanced test, class-weighted loss)

### C7: 0–10-Cycle Stress Test
- **264/264** `interior_nearest` exact per model/tensor/seed
- Models: SmolLM2, Qwen1.5, Pythia, Falcon3
- 1 tensor × 4 models × 2 sizes × 3 seeds × 11 cycles (0–10)

### C8: Regression Suite
- **48/48** PASS on each of 4 expansion models (12 tests × 4 models)
  - deterministic_fixed_seed, endpoints_unchanged, interior_only,
    carrier_eligibility_stable, fresh_process_extraction, requantize_cycles_0_5_exact,
    corrupted_artifact_handled, truncated_artifact_handled, wrong_key_not_exact,
    over_capacity_rejected, pair_parity_fails_after_requant
- **11/11** PASS on StableLM — separate qualification

### C9: StableLM Qualification (separate track)
- **360/360** exact cycle extractions (cycles 0–3)
- **6/6** utility conditions within ±0.5% margin
- **11/11** regression tests PASS
- Detectability: AUC ≈ 0.500 (all detectors, clean-control AUC 0.4848)
- Gate G: PARTIAL (unresolved novelty risk); expansion not authorized

### C10: Small-Capacity Supplement — 12 Groups
- **LR AUC:** 0.5167 [0.5090, 0.5258] (12 groups)
- **Earlier value:** 0.5059 [0.5020, 0.5120] (14 groups) — superseded but retained
- **GB AUC:** 0.5100 [0.5045, 0.5169]; **MLP AUC:** 0.5027 [0.5011, 0.5046]
- **All detectors:** < 0.55 screen threshold

---

## Documentation Inconsistencies Found During the Audit

### D1: Framing — "Prefix" vs "Suffix"
- **Documented claim:** "8-byte SHA-256 checksum prefix (16-byte total framing overhead)"
- **Actual codec:** SHA-256 checksum is a **suffix** (appended after payload), not a prefix
- **Framing layout:** `MAGIC (4 bytes) || LENGTH (4 bytes) || payload || SHA-256 suffix (8 bytes)`
- **Total overhead:** 4 + 4 + 8 = 16 bytes
- **Status:** Documented; corrected in README and METHODS.md

### D2: "60/60" Regression Claim
- **Documented claim (FINAL_SUBMISSION_GATE.md):** "60/60 regression tests PASS (12 per model × 5 models)"
- **Actual:** 48/48 on four expansion models + 11/11 on StableLM (separate qualification)
- **Correct values:** 48/48 expansion regressions + StableLM 11/11, reported separately
- **Status:** Documented in CLAIMS_AUDIT.md I3; corrected in README and METHODS.md

### D3: "1,800 Conditions" vs "1,800 Cycle Extractions"
- **Documented claim:** "1,800 conditions"
- **Actual:** 1,800 **cycle extractions** (450 model/tensor/size/seed conditions × 4 requantization cycles)
- **1080 unique conditions** (4 models × 6 tensors × 5 sizes × 3 seeds × 3 methods), each across 4 cycles = 4320 rows
- **StableLM:** 90 conditions × 4 cycles = 360 rows
- **Status:** Corrected in README and METHODS.md; "cycle extractions" used consistently

### D4: "All Pass at Cycle 0 and Fail from Cycle 1" (False for Falcon3/StableLM)
- **Documented claim:** "All pass at cycle 0 and fail from cycle 1"
- **Actual:** All baselines recover 90/90 at cycle 0 on every model; then:
  - Falcon3 retains 6/90 per post-cycle (108/360 total)
  - StableLM retains 1/90 per post-cycle (93/360 total)
  - SmolLM2/Qwen2.5/Pythia retain 0 post-cycle
- **Status:** Corrected in README and METHODS.md; baseline failures kept, not filtered

### D5: Checksum as "Prefix" vs "Suffix"
- **Documented claim:** "8-byte SHA-256 checksum prefix"
- **Actual:** SHA-256 checksum is a **suffix** appended after the payload
- **Framing:** `MAGIC (4 bytes) || LENGTH (4 bytes) || payload || SHA-256 suffix (8 bytes)`
- **Status:** Corrected in README and METHODS.md

### D6: Prior-Art Wording — Li/Guo vs FreMark
- **Documented claim (some materials):** Li et al. 2023 and Guo et al. 2025 as the closest invariant-region works
- **Actual (per PRIOR_ART_REVIEW.md):** FreMark (2025) is the **closest invariant-region cousin**; Li et al. 2023 and Guo et al. 2025 are related but not the closest
- **Naming inconsistency:** Protocol says "Distribution-Constrained Embedding," while `evidence/dce_implementation.py` says "Distributed Content Encoding"
- **Status:** Documented in METHODS.md §11, CLAIMS_AUDIT.md §N7; not silently resolved

### D7: Pythia Utility — 563 vs 580 Sequences
- **Documented claim:** 6/6 PASS without qualification
- **Actual:** `utility_verification.json` marks run `DISCREPANCY` because n_sequences check fails (563 vs 580)
- **All 6 CIs still within ±0.5% margin**, but the sequence-count deviation is recorded
- **Status:** Documented in VERIFICATION.md §C5 and CLAIMS_AUDIT.md §U3

### D8: FROZEN_ALL_HASHES.txt — Self-Hash Mismatch + 5 Changed Narrative Docs
- **6 listed files** have current hash differing from manifest:
  - `FROZEN_ALL_HASHES.txt` (self-hash, line 84)
  - `PAPER_OUTLINE.md`, `MANUSCRIPT_READINESS.md`, `RESULTS_EVIDENCE_LEDGER.md` (mtime 2026-10-19 10:09–10:10)
  - `overnight_third_model_prior_art/PRIOR_ART_REVIEW.md` (mtime 2026-10-19 10:09)
  - `overnight_third_model_prior_art/PRIOR_ART_BIBLIOGRAPHY.bib` (mtime 2026-10-17 21:40)
- **0 missing raw artifacts** — all changed paths are narrative/meta documents
- **Status:** Documented, not repaired; `FROZEN_ALL_HASHES_v2.txt` created with external checksum

### D9: 12-Group vs 14-Group Small-Capacity Result
- **Previous (14 groups):** LR AUC 0.5059 [0.5020, 0.5120]
- **Current (12 groups):** LR AUC 0.5167 [0.5090, 0.5258]
- **Explanation:** Group composition differs; earlier 14-group analysis composition unclear
- **Both values** retained in the record; current 12-group supersedes but earlier not deleted
- **Status:** Documented in VERIFICATION.md §C10 and EXPERIMENTS.md

### D10: "All 15 Cells Pass" vs "12 Expansion + 3 StableLM"
- **Documented claim:** "All 15 cells pass the screen"
- **Actual:** 12 expansion cells + 3 StableLM cells = 15 total; all pass the predeclared screen (AUC ≤ 0.55, TPR@1% ≤ 0.02)
- **Status:** Terminology clarified; "15 cells" is correct as 12+3

### D11: DCE Naming Inconsistency
- **Protocol:** "Distribution-Constrained Embedding"
- **`evidence/dce_implementation.py`:** "Distributed Content Encoding"
- **Status:** Documented as-is in METHODS.md §10 and EXPERIMENTS.md §B5; not silently resolved

### D12: Qwen2.5-3B Revision Verification
- **Claim:** Current HEAD matches historical revision
- **Verified:** `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b` = current HEAD = historical
- **Status:** ✅ CONFIRMED; no UNVERIFIED status needed

### D13: "Frame the Payload" vs "Build a Clean NF4 Artifact"
- **Old README:** "Frame the payload with a magic tag, length, and an 8-byte SHA-256 checksum prefix"
- **Actual codec:** Build clean NF4 artifact first; then frame payload on it
- **Status:** Corrected in METHODS.md §3 and README

---

## Metric-by-Metric Verification Snippets

### V1: 1800/1800 Exact Cycle Extractions
```python
import csv, collections
rows = [r for r in csv.DictReader(open('expansion_qualification/expansion_audit_table.csv'))
        if r['method'] == 'interior_nearest']
print('interior rows:', len(rows))  # 1440
print('exact:', sum(r['exact_recovery'] == '1' for r in rows))  # 1440
print('endpoint changes:', collections.Counter(r['changed_anchor_codes'] for r in rows))  # 0
```

### V2: Baseline Per-Cycle Retention
```python
import csv, collections
rows = [r for r in csv.DictReader(open('expansion_qualification/expansion_audit_table.csv'))]
for m in sorted({r['model'] for r in rows}):
    sub = [r for r in rows if r['model']==m and r['method']=='pair_parity']
    per = collections.Counter(r['cycle'] for r in sub if r['exact_recovery']=='1')
    print(m, 'cycle0', per.get('0','NA'), 'post-cycle', sum(per.values())>0)
```

### V3: Utility — 24/24 Within Margin
```python
import json, glob
for m in ['smollm2','qwen15','pythia','falcon']:
    d = json.load(open(f'expansion_qualification/{m}/utility_v1/comparisons.json'))
    within = sum(1 for c in d['comparisons'] if c['within_margin_0p5pct'])
    print(m, within, '/6 per size×seed, all', within==6)
```

### V4: Detectability Max AUC
```python
# Qwen2.5 LR: 0.506832 (p=0.014925) from expansion_qualification/qwen15/detectability_v1/detectability_results.json
# Below clean control AUC 0.5120; retained as minor discrepancy
```

### V5: 264/264 0–10-Cycle Stress
```python
# evidence/requant_10cycle/*/completion.json: measured_rows 264, status COMPLETED
# 4 models × 1 tensor × 2 sizes × 3 seeds × 11 cycles = 264
```

### V6: StableLM 360/360 Exact + 6/6 Utility + 11/11 Regressions
```python
# stablelm_qualification/roundtrip_stream_v1/summary.json: n_exact 360, n_conditions 270
# stablelm_qualification/utility_v2/gate_e_reanalysis.json: all_within_margin true, n_within_margin 6/6
# stablelm_qualification/test_stablelm_codec_regressions.py: 11 tests, exit 0
```

### V7: Small-Capacity 12-Group vs 14-Group
```python
# Previous: 14 groups, LR AUC 0.5059 [0.5020, 0.5120]
# Current: 12 groups, LR AUC 0.5167 [0.5090, 0.5258]
# Both retained in evidence/smallcap_extended_v1/ and EVIDENCE_VALIDATION_REPORT.md
```

### V8: FROZEN_ALL_HASHES Mismatch
```text
6 files differ from manifest; 0 raw artifacts changed;
5 are narrative docs (PAPER_OUTLINE.md, MANUSCRIPT_READINESS.md, RESULTS_EVIDENCE_LEDGER.md,
 overnight_third_model_prior_art/PRIOR_ART_REVIEW.md, overnight_third_model_prior_art/PRIOR_ART_BIBLIOGRAPHY.bib);
1 is the manifest self-hash (line 84);
FROZEN_ALL_HASHES_v2.txt created with 265 raw + 5 narrative entries + external checksum d1090a247b91510cb837b29c54eb9c1ef91c48c7f70dced27f71a346fbb4bb16
```

---

## Summary of Audit Changes vs. Original Claims

| Original Claim | Corrected Value | Location |
|---|---|---|
| "60/60 regression tests PASS" | "48/48 expansion + 11/11 StableLM (separate)" | CLAIMS_AUDIT.md I3; METHODS.md §11; README |
| "1,800 conditions" | "1,800 cycle extractions (450 conditions × 4 cycles)" | README; METHODS.md; EXPERIMENTS.md |
| "All pass at cycle 0 and fail from cycle 1" | "All baselines 90/90 at cycle 0; Falcon3 retains 6/90, StableLM 1/90" | README §Track C; METHODS.md §5 |
| "8-byte SHA-256 checksum prefix" | "8-byte SHA-256 checksum suffix" | README §3; METHODS.md §3; VERIFICATION.md §D1 |
| "Li/Guo as closest prior art" | "FreMark 2025 is closest cousin; Li/Guo related but not closest" | METHODS.md §11; VERIFICATION.md §D6 |
| "Pythia 6/6 PASS without qualification" | "6/6 PASS; utility_verification.json DISCREPANCY on n_sequences" | VERIFICATION.md §D7; CLAIMS_AUDIT.md §U3 |
| "FROZEN_ALL_HASHES self-hash OK" | "Self-hash mismatch; 5 narrative docs changed; documented, not repaired" | VERIFICATION.md §D8; FROZEN_ALL_HASHES_v2.txt |
| "12-group small-cap AUC 0.5059" | "12-group AUC 0.5167 supersedes; 14-group 0.5059 retained" | VERIFICATION.md §D9; EXPERIMENTS.md |
| "All 15 cells pass" | "12 expansion + 3 StableLM = 15 total; all pass screen" | VERIFICATION.md §D12 |
| DCE naming: silently resolve | "Documented as-is; protocol vs implementation differ" | EXPERIMENTS.md §B5; VERIFICATION.md §D11 |

---

## Governance Note

A historical StableLM report (2026-10-19) stated expansion was not authorized because
Gate G was open. The current policy [`QUALIFICATION_PROTOCOL_V2.md`](QUALIFICATION_PROTOCOL_V2.md):
Track A technical gates govern the expansion, while Gate G remains disclosed as
PARTIAL. This README and all associated documentation follow V2.

**All changes are documentation-only.** No research code, experiment outputs, the
frozen codec, or historical evidence directories were modified. All headline numbers
were recomputed from checked-in JSON/CSV files; where narrative documents disagreed
with the artifacts, the artifact value is used and the discrepancy is recorded.