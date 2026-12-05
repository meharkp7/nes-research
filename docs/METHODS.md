# METHODS.md — Track C Specification, Track A Method Definitions, Track B Receiver Contracts

**Status:** Frozen — matches frozen codec `nf4_anchor_channel.py` (SHA-256: `07ce008dcabebb7ac0d4fa10c88251bf10dc9f2a7ae27dfc79bf23b8cd75b764`)
**Date:** 2026-10-21
**Commit:** `5b40120` (`research/contract-b-b14-and-evaluation`)

---

## 1. NF4 Quantization Layout (BitsAndBytes)

| Parameter | Value |
|-----------|-------|
| Quantization type | NF4 (NormalFloat-4) |
| Block size | 64 weights per block |
| Nested (double) quantization | True |
| Quantization storage | uint8 (4-bit packed) |
| Compute dtype | float16 |
| Quantile estimation | NormalFloat (mean=0, std=1) |

**Block structure:** Each block of 64 weights shares a single scale and zero-point. The 64 4-bit codes are packed into 32 bytes (2 codes per byte). Nested quantization quantizes the block scales themselves.

---

## 2. Carrier Eligibility: Interior Codes Only

### 2.1 Codebook Indices
NF4 codebook has 16 levels: indices 0–15.
- **Endpoints (anchors):** 0 and 15 — **never used as carriers, never rewritten**
- **Interior carriers:** indices 1–14 — eligible for payload embedding

### 2.2 Eligibility Mask
For each 64-weight block, compute a boolean mask:
```
eligible[i] = (code[i] >= 1) and (code[i] <= 14)
```
Only eligible positions participate in payload embedding.

---

## 3. Embedding Operation: Nearest-Same-Parity Interior Mapping

### 3.1 Payload Preparation
- Payload: arbitrary bit string of length `L` bits
- Framing: `MAGIC (32 bits) || length (16 bits) || payload (L bits) || checksum (16 bits CRC)`
- Total framed bits: `L + 64`
- Seeds: 20261016, 20261017, 20261018 (deterministic payload generation)
- Key derivation: `key = SHA-256("NES-development-{seed}")[:32]`

### 3.2 Carrier Selection (Deterministic)
For each embedded bit:
1. Derive carrier positions from key + tensor name + framed bit index (deterministic PRNG)
2. Only eligible (interior) positions are candidates
3. Carrier set is stable across requantization cycles (verified)

### 3.3 Embedding Operation (per carrier)
Let `c` be the original 4-bit code at a carrier position (`1 ≤ c ≤ 14`).
Let `b ∈ {0,1}` be the payload bit to embed.

**Target parity:** `p = b` (even for 0, odd for 1)

**Operation:**
```
if (c % 2) == p:
    c' = c  # already correct parity
else:
    # Move to nearest interior code with target parity
    if c == 1:  c' = 2   # only even neighbor
    elif c == 14: c' = 13  # only odd neighbor
    else:
        # Two candidates: c-1 and c+1 (both in 1..14)
        # Choose nearest by absolute difference
        if abs((c-1) - c) <= abs((c+1) - c):
            c' = c-1
        else:
            c' = c+1
```

**Key invariants:**
- `c' ∈ [1, 14]` (never 0 or 15)
- `(c' % 2) == p` (correct parity)
- `|c' - c| = 1` (minimal change)
- Endpoints 0 and 15 are **never** written

### 3.4 Baseline (for comparison): `pair_parity`
```
c' = (c & 14) | b   # Forces parity by masking LSB; can write 0 or 15
```
This baseline mutates endpoints and fails under requantization.

---

## 4. Extraction

### 4.1 Framing Verification
1. Load embedded tensor, unpack NF4 codes
2. Re-derive carrier positions from key + tensor name
3. Read parity bits at carrier positions → recover framed bitstream
3. Verify MAGIC, length, checksum
4. Return payload

### 4.2 Extraction Robustness
- Carrier positions recomputed from (stego codes, key, tensor name) — **stable under requantization**
- No clean cover or original weights needed for extraction
- Extraction fails (checksum mismatch) if artifact corrupted or wrong key

---

## 5. Requantization Protocol

### 5.1 Cycle Definition
One cycle = dequantize NF4 → float16 → quantize back to NF4 (same block size, nested stats)
- Implemented via `requantize(tensor, state)` in frozen codec
- Cycles 0–3: primary matrix (reported)
- Cycles 0–5: stress test (regression suite only)

### 5.2 Invariants Verified
| Invariant | Verification |
|-----------|--------------|
| Payload exact recovery (BER=0) | All cycles 0–3, all models, all sizes, all seeds |
| Carrier set stability | Carrier positions identical across cycles |
| Endpoint preservation | `changed_anchor_codes = 0` everywhere |
| Byte-idempotence | Identical artifact SHA across cycles 0–3 |
| Baseline failure | `pair_parity` fails from cycle 1 (checksum mismatch) |

---

## 6. Payload Parameters

| Parameter | Value |
|-----------|-------|
| Payload sizes | 1000, 5000, 10000, 20000, 50000 bits |
| Seeds | 20261016, 20261017, 20261018 |
| Framing overhead | 64 bits (MAGIC 32 + length 16 + CRC 16) |
| Seeds used | 20261016, 20261017, 20261018 |

---

## 6. Tensor Selection (6 per model)

Depth × Projection rule: early/mid/late × (attention q/k/v, mlp up/down/gate)

| Model | Layers | Tensor naming convention |
|-------|--------|--------------------------|
| SmolLM2-1.7B | 24 | `model.layers.{L}.self_attn.{q,k,v}_proj.weight`, `model.layers.{L}.mlp.{up,down,gate}_proj.weight` |
| Qwen2.5-1.5B | 28 | Same as above (Llama family) |
| Pythia-1.4b | 24 | `gpt_neox.layers.{L}.attention.query_key_value.weight` (fused QKV), `mlp.{up,down,gate}` |
| Falcon3-1B | 18 | Llama family naming, 18 layers |
| StableLM-2-1.6B | 24 | Llama family, `model.layers.{0,11,23}.self_attn.{q,k,v}_proj.weight`, `mlp.{up,down,gate}` |

---

## 7. Payload Sizes & Seeds

| Size (bits) | Seeds | Framed bits | Carrier bits needed |
|-------------|-------|-------------|---------------------|
| 1,000 | 3 | 1,064 | 1,064 |
| 5,000 | 3 | 5,064 | 5,064 |
| 10,000 | 3 | 10,064 | 10,064 |
| 20,000 | 3 | 20,064 | 20,064 |
| 50,000 | 3 | 50,064 | 50,064 |

Carrier utilization: 0.03%–1.2% of interior codes (well below capacity).

---

## 8. Frozen Codec Reference

**File:** `code/nes-llm/src/experiments/nf4_anchor_channel.py`  
**SHA-256:** `07ce008dcabebb7ac0d4fa10c88251bf10dc9f2a7ae27dfc79bf23b8cd75b764`

**Key functions:**
- `unpack(codes)` → unpack uint8 to 4-bit codes
- `pack(codes)` → pack 4-bit codes to uint8
- `eligible(codes)` → boolean mask of interior codes (1–14)
- `carrier_positions(codes, framed_bits, key, tensor, method)` → deterministic carrier positions
- `eligible(carrier_positions)` → filter eligible carriers
- `embed(raw, payload, key, tensor, method, codebook)` → returns (stego, info)
- `extract(stego, key, tensor, method)` → payload bytes
- `pack(codes)` / `unpack(codes)` — packing/unpacking 4-bit codes
- `requantize(tensor, state)` → dequantize + requantize cycle

**Frozen:** This file has not changed since commit `c81edda` (2026-10-17). SHA-256 verified at every pipeline stage.

---

## 9. Track A — Five Residual-Stream Methods

These methods operate on the FP16 quantization residual
`R = W_FP16 − dequantize(W_NF4)`, not on packed NF4 codes.

| Method | Mechanism | What the evidence shows |
|---|---|---|
| **sign** | Set the residual sign to the payload bit. | 7/7 models, 10,256 bits, BER 0. Neural detector fails: 0/7 within the 0.55 gate (0.556–0.781). |
| **magnitude-aware** | Sign bit plus a per-carrier magnitude margin. | 7/7 models, BER 0; detector passes 1/7 (Mistral, 0.525); range 0.525–0.781. |
| **QAE** | Quantization-aware margin around the residual; sign readout. | 7/7 models, BER 0; detector fails 0/7 (0.556–0.838). |
| **LWE-inspired grid/parity** | Shift residuals onto alternating parity intervals of a key-derived grid. | 7/7 bit recovery, BER 0; detector at 0.500 (7/7). But keyless channel recovery succeeds (BER 0.0), so the security gate fails. |
| **split sign/parity** | Disjoint sign and parity carrier subsets with a tunable fraction. | 5/5 fractions recover at BER 0. Detector fails 4/5; only pure parity (fraction 1.0) reaches 0.500. |

**Scope:** exp18 covers four methods × seven models (28/28 bit round trips).
The separate saved corpus covers all five methods × seven model IDs at 36,128
bits with exact recovery. Track A is **not** a complete 5-method × 7-model
utility or detector matrix. Historical failures remain visible: exp7 neural
detection 0.705 (FAIL), exp13 keyless LWE recovery (FAIL), and four exp23
surgery cells with nonzero BER.

**Evidence:** [`results/`](results/),
[`PHASE3_CONSOLIDATED_SEVEN_METHOD.md`](PHASE3_CONSOLIDATED_SEVEN_METHOD.md), and
[`PHASE2_RESIDUAL_DETECTOR_READINESS.md`](PHASE2_RESIDUAL_DETECTOR_READINESS.md).

---

## 10. Track B — QSE / DCE Packed NF4

Track B evaluates two packed-NF4 candidates through a saved-artifact protocol.

| Method | Receiver contract | Corpus result | Main limitation |
|---|---|---|---|
| **QSE** | Reference-assisted: the artifact stores clean NF4 reference values at carrier positions. | 36,128/36,128 bits exact on 7 model IDs. An earlier QSE run failed at BER 0.3983; it is retained as a separate record. | Not blind or artifact-only. Single-tensor pilot also failed at BER 0.4016. |
| **DCE** | Packed-code parity: the decoder reads the low bit of selected packed NF4 codes. | 36,128/36,128 bits exact on 7 model IDs. Single-tensor pilot recovered 10,000/10,000 bits. | No full-model utility measurement. Naming differs across historical files. |

The 20261011 model-grouped detector evaluation reports test ROC-AUCs of
0.5005/0.5004 for QSE (LR/HGB) and 0.5011/0.5010 for DCE (LR/HGB). Source
revision matching is **UNVERIFIED**, the split has one validation and two test
model IDs, and blocks within artifacts may be correlated. A separate 20261010
mixed-block benchmark (random forest pooled AUC 0.6641; grouped OOF 0.7501)
remains visible and must not be merged with the method-specific results.

**Evidence:** [`PHASE1_PACKED_NF4_EVIDENCE_AUDIT.md`](PHASE1_PACKED_NF4_EVIDENCE_AUDIT.md),
[`nes-llm/docs/experiments/`](nes-llm/docs/experiments/), and the copied
extraction records in
[`artifacts/closeout_20261016/evidence.json`](artifacts/closeout_20261016/evidence.json).

---

## 11. Frozen Codec Reference (Full)

**File:** `code/nes-llm/src/experiments/nf4_anchor_channel.py`  
**SHA-256:** `07ce008dcabebb7ac0d4fa10c88251bf10dc9f2a7ae27dfc79bf23b8cd75b764`

This file is the canonical specification for the `interior_nearest` method. It
has been verified unchanged across all pipeline stages, from raw experiment
outputs to the final audit reports. No modification has been made since
commit `c81edda` (2026-10-17). The hash is re-verified at the top and bottom of
every audit run.

---

## 12. Historical Artifact References (Do Not Modify)

- `expansion_qualification/EXPANSION_QUALIFICATION_REPORT_V1.md` — expansion scope, utility table, manifest note
- `expansion_qualification/expansion_audit_table.csv` — 4,320 raw roundtrip rows
- `stablelm_qualification/STABLELM_QUALIFICATION_REPORT.md` — StableLM gates, 360/360 roundtrip, 11/11 regressions
- `manuscript_prep/CLAIMS_AUDIT.md` — claim classifications and prohibited wording
- `manuscript_prep/RESULTS_EVIDENCE_TABLE.md` — Track C evidence map and source paths
- `manuscript_prep/FINAL_SUBMISSION_GATE.md` — contains conflicting "60/60" and "1,800 conditions" wording (documented, not repaired)
- `PHASE3_CONSOLIDATED_SEVEN_METHOD.md` — authoritative Track A/B claims table and retained failures
- `overnight_third_model_prior_art/PRIOR_ART_REVIEW.md` — novelty/Gate G evidence and precise overlap wording
- `FROZEN_ALL_HASHES_v2.txt` — versioned manifest with external checksum
- `FROZEN_ALL_HASHES_v2.txt.sha256` — external checksum of v2 manifest