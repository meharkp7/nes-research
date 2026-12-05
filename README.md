# NES — Neural Embedding Steganography in NF4-Quantized Language Models

Research repository for **Neural Embedding Steganography (NES)**: embedding and
recovering payloads in the weights of quantized language models. The primary
method, `interior_nearest`, operates on packed NF4 codes, leaves endpoint codes
untouched, and remains exact through repeated dequantize/requantize cycles.

**Status:** research repository / manuscript preparation. This README documents
checked-in evidence. The 2026-12-06 documentation audit recomputed the headline
metrics from output files; it did not re-run model experiments.

**Frozen codec:** `code/nes-llm/src/experiments/nf4_anchor_channel.py`  
**SHA-256:** `07ce008dcabebb7ac0d4fa10c88251bf10dc9f2a7ae27dfc79bf23b8cd75b764`

> **Track separation.** Track C (`interior_nearest`), Track A (five residual
> methods), and Track B (QSE/DCE packed NF4) use different carrier substrates,
> receivers, and evaluation designs. Metrics and claims are never pooled across
> tracks.

---

## At a glance

| Track | Method family | Carrier substrate | Strongest evidence | Status |
|---|---|---|---|---|
| **C** | `interior_nearest` anchor-preserving NF4 codec | Packed NF4 code indices | 1,800/1,800 exact cycle extractions; utility within ±0.5%; detector screen near chance | Primary result |
| **A** | Five residual-stream methods | FP16 quantization residual | 28/28 bit round trips (4 methods × 7 models); five-method corpus at 36,128 bits exact | Partial matrix; failures retained |
| **B** | QSE and DCE candidates | Packed NF4 artifact | 36,128-bit corpus exact for both methods (7 model IDs each) | Artifact-level only; utility not measured |

---

## Track C — verified headline results

- **Exact recovery:** 1,800/1,800 cycle extractions (450 model/tensor/size/seed
  conditions × 4 requantization cycles) at BER 0. Five models, six tensors per
  model, sizes 1k–50k bits, three seeds, cycles 0–3.
- **Baselines fail:** each baseline recovers 90/90 at cycle 0 on every model,
  then collapses after requantization. Falcon3 retains 6/90 per post-cycle
  (108/360 total) and StableLM retains 1/90 (93/360); the other three retain 0
  (90/360). Failures are kept, not filtered.
- **Endpoint preservation:** zero endpoint-code changes in every
  `interior_nearest` extraction (1,440/1,440 expansion rows; 360/360 StableLM).
- **Byte idempotence:** one distinct artifact SHA-256 per condition across
  cycles 0–3.
- **Utility:** 24/24 expansion conditions and 6/6 StableLM conditions have
  paired 95% CIs inside the predeclared ±0.5% relative-PPL margin on wikitext-2.
  Largest absolute point estimate: 0.0101% (expansion), 0.0139% (StableLM).
- **Detectability screen:** 5 models × 3 detectors = 12 expansion cells + 3
  StableLM cells. Maximum AUC 0.5068 (Qwen2.5-1.5B logistic regression,
  permutation p = 0.0149), below the 0.55 screen and below that model's
  clean-vs-clean control (0.5120). Maximum TPR@1% FPR is 0.0106, below the
  0.02 screen. All 15 cells pass the predeclared screen.
- **Held-out checkpoint detector:** leave-one-model-out neural detector on four
  checkpoints gives mean AUC **0.5004 ± 0.0003** (balanced test, class-weighted
  loss).
- **Repeated requantization:** `interior_nearest` recovers 264/264 in a
  single-tensor 0–10-cycle stress test. The regression suite passes 12/12 on
  each of the four expansion checkpoints (48/48) and 11/11 on StableLM in its
  separate qualification.

---

## Methodology

```mermaid
flowchart TB
  subgraph TC["Track C — interior_nearest (primary method)"]
    direction LR
    C0["FP16 weights"] --> C1["NF4 quantize<br/>block 64 · nested statistics"]
    C1 --> C2["Packed 4-bit codes"]
    C2 --> C3{"Eligible carriers<br/>interior codes 1–14<br/>block retains 0 or 15"}
    C3 -->|"endpoints 0 / 15<br/>never rewritten"| C4["Framed payload<br/>magic · length · data · SHA-256 suffix"]
    C4 --> C5["Keyed carrier positions<br/>key + tensor name"]
    C5 --> C6["Nearest interior code<br/>with target parity"]
    C6 --> C7["Stego packed artifact"]
    C7 --> C8["Dequantize → requantize<br/>0–3 matrix · 0–5 regression · 0–10 stress"]
    C8 --> C9["Parity readout<br/>+ length / checksum check"]
    C9 --> C10["Payload recovered<br/>BER = 0"]
  end

  subgraph TA["Track A — five residual methods (separate lane)"]
    direction LR
    A0["FP16 residual<br/>R = W_FP16 − dequant(NF4)"] --> A1["sign<br/>magnitude-aware<br/>QAE<br/>LWE-inspired grid/parity<br/>split sign/parity"]
    A1 --> A2["Method-specific<br/>receiver"]
  end

  subgraph TB["Track B — QSE / DCE packed NF4 (separate lane)"]
    direction LR
    B0["Packed NF4 artifact"] --> B1["QSE<br/>reference-assisted residual receiver"]
    B0 --> B2["DCE<br/>packed-code parity receiver"]
  end
```

*Source:* [`docs/figures/methodology.mmd`](docs/figures/methodology.mmd).

The Track C pipeline is deliberately minimal:

1. Build a clean NF4 artifact from the FP16 tensor (64-weight blocks, nested
   statistics); the codec operates on its packed 4-bit codes.
2. Restrict carriers to interior codes 1–14 in blocks that still contain an
   endpoint code (0 or 15). Anchorless blocks are excluded.
3. Frame the payload with a 4-byte magic tag, 4-byte length, and 8-byte
   SHA-256 checksum suffix (16 bytes total).
4. Select carrier positions deterministically from the key and tensor name.
5. Move each carrier to the nearest interior code with the target parity. The
   decoder reads the parity bits and verifies the frame.

The receiver needs only the packed artifact, the key, the tensor name, and the
fixed protocol. It does not need the clean cover or original FP16 weights.

---

## The three research tracks

### Track C — `interior_nearest` (primary)

**Question:** can a payload survive NF4 requantization without changing the
quantization anchors?

The method keeps endpoint codes 0 and 15 untouched and requires every eligible
block to retain an endpoint. It embeds in the parity of interior code indices.
Because the carrier set is recomputed from the stego artifact and the eligible
mask is preserved, extraction remains stable across dequantize/requantize
cycles. The comparison baselines (`pair_parity`, `nearest_parity`) write
endpoints and fail after the first requantization.

**Evidence:** [`expansion_qualification/`](expansion_qualification/),
[`stablelm_qualification/`](stablelm_qualification/), and
[`manuscript_prep/RESULTS_EVIDENCE_TABLE.md`](manuscript_prep/RESULTS_EVIDENCE_TABLE.md).

### Track A — five residual-stream methods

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

### Track B — QSE / DCE packed NF4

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

## Experiment comparison

| Experiment | Track | Scope | Verified result | Status |
|---|---|---|---|---|
| Roundtrip matrix | C | 5 models × 6 tensors × 5 sizes × 3 seeds × 4 cycles | 1,800/1,800 exact; BER 0 | **PASS** |
| Baseline comparison | C | Same matrix | 90–108/360 per expansion model; 93/360 StableLM | **FAIL retained** |
| Utility (paired PPL) | C | 4 expansion models + StableLM; 10k/50k bits × 3 seeds | 24/24 + 6/6 CIs within ±0.5% | **PASS** |
| Detectability screen | C | 5 models × 3 detectors; 86,016 rows per model | Max AUC 0.5068; max TPR@1% 0.0106 | **PASS** (Qwen LR note) |
| Held-out neural | C | 4 checkpoints, leave-one-model-out | Mean AUC 0.5004 ± 0.0003 | **PASS** |
| Small-capacity supplement | C | 12 groups, k/v projections, 50k bits | LR AUC 0.5167 [0.5090, 0.5258] | **Exploratory** |
| 0–10-cycle stress | C | 1 tensor × 4 models × 2 sizes × 3 seeds × 11 cycles | 264/264 exact | **PASS** |
| Regression suite | C | 4 expansion checkpoints; StableLM separate | 48/48; StableLM 11/11 | **PASS** |
| Strategy × model matrix | A | 4 methods × 7 models, 10,256 bits | 28/28 BER 0 | **Recovery PASS**; detector mixed |
| Production sign | A | 7 models, 48,256 bits | 7/7 BER 0 | **PASS** |
| Saved corpus | A | 5 methods × 7 model IDs, 36,128 bits | 5/5 methods exact on 7 IDs | **PASS** (selected tensors) |
| Neural / keyless failures | A | Qwen sign; LWE keyless | 0.705 detector; keyless BER 0.0 | **FAIL retained** |
| Packed corpus | B | QSE/DCE × 7 model IDs, 36,128 bits | 7/7 each exact | **PASS** with receiver limits |
| Grouped detector | B | 6.1M rows, 7 model groups, 4/1/2 split | 0.5004–0.5011 | **Near chance**; revision UNVERIFIED |
| Historical RF detector | B | 606k rows, 3 model IDs | RF 0.6641 pooled; 0.7501 grouped OOF | **Separate result** |

A fuller experiment index, including sources and caveats, is in
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## Limitations and claim boundaries

- **Scale:** five Track C models at 1B–1.7B parameters (Falcon3-1B,
  Pythia-1.4B, Qwen2.5-1.5B, StableLM-2-1.6B, SmolLM2-1.7B); six tensors per
  model; payloads up to 50k bits in the matrix. The 10M-bit result is Track A
  only.
- **Requantization:** the full matrix covers cycles 0–3. Cycles 0–5 are covered
  by regression tests; 0–10 is a single-tensor stress test, not a full matrix.
- **Utility:** wikitext-2 perplexity only. Pythia uses 563 sequences instead of
  580 because of its tokenizer; all six Pythia conditions still pass the margin,
  but `utility_verification.json` marks the run `DISCREPANCY` because the
  sequence-count check fails. No generation or downstream-task evaluation.
- **Detectability:** three detectors and 16 features. The main evaluation has
  six independent tensor groups. The 12-group small-capacity result is
  exploratory and above chance (LR AUC 0.5167), though below the predeclared
  0.55 screen; an earlier 14-group value (0.5059) is superseded by the 12-group
  re-analysis and retained in the record. Qwen2.5-1.5B LR is nominally
  significant (p = 0.0149) but below its own clean control (0.5120); it is
  retained as an unresolved minor discrepancy.
- **Track A:** partial matrix. The LWE-inspired method's keyed branch is
  inactive in the shipped path (keyless recovery BER 0.0); its utility is
  measured on two models only. Saved-corpus source revisions are not verified
  as a group.
- **Track B:** artifact bundles, not full Hugging Face checkpoints. QSE is
  reference-assisted. Source-revision matching is UNVERIFIED. Full-model
  utility is NOT MEASURED. The 20261010 random-forest result is a separate
  mixed-block benchmark, not a QSE/DCE method arm.
- **Novelty (Gate G): PARTIAL.** Nearest-same-parity code-index embedding
  overlaps NID (2016) and CNV-QIM (2008). FreMark (2025) is the closest
  invariant-region cousin; Li et al. (2023) and Guo et al. (2025) are related
  but not the closest. FreMark's full text remains paywalled. The defensible
  contribution is narrow: the NF4 packed-code formulation, explicit endpoint
  exclusion, and the repeated-requantization exactness result. No "first" or
  "unprecedented" claim is made.
- **Provenance:** `FROZEN_ALL_HASHES.txt` has a self-hash mismatch. Five
  narrative/meta documents changed after the manifest was written; zero raw
  artifacts were affected. This is documented, not repaired. A successor
  manifest, `FROZEN_ALL_HASHES_v2.txt`, has an external checksum.

**Governance note.** A historical StableLM report (2026-10-19) said expansion
was not authorized because Gate G was open. The current policy is
[`QUALIFICATION_PROTOCOL_V2.md`](QUALIFICATION_PROTOCOL_V2.md): Track A
technical gates govern the expansion, while Gate G remains disclosed as
PARTIAL. This README follows V2.

---

## Repository map

| Path | Contents |
|---|---|
| [`code/nes-llm/`](code/nes-llm/) | Clean implementation tree: frozen codec, embedding strategies, experiment code, scripts. |
| [`nes-llm/`](nes-llm/) | Historical project tree: research notes, protocol documents, duplicate codec, experiment scripts, and some large datasets. The codec hash matches `code/nes-llm/`. |
| [`expansion_qualification/`](expansion_qualification/) | Track C expansion drivers, audit CSV, integrity/regression/utility outputs for SmolLM2, Qwen2.5-1.5B, Pythia, Falcon3. |
| [`stablelm_qualification/`](stablelm_qualification/) | Track C StableLM-2-1.6B qualification: roundtrip, detectability, utility, tables, reports. |
| [`results/`](results/) | Track A experiment JSON (exp3–exp27), including retained failures. |
| [`evidence/`](evidence/) | Local NF4 checkpoints, held-out neural results, small-capacity supplement, 10-cycle stress test. |
| [`artifacts/`](artifacts/) | Frozen closeout evidence, including copied JSON/CSV sources and hashes. |
| [`out/`](out/) | Detector outputs and feature exports; large and partially historical. |
| [`cache/`](cache/) | Mostly cleared local cache. Use `artifacts/closeout_20261016/evidence.json` for copied records. |
| [`manuscript_prep/`](manuscript_prep/) | Manuscript draft, methods spec, evidence table, claims audit, reproducibility notes. |
| [`docs/`](docs/) | Documentation added by the readability audit: methods, experiments, repository map, reproduction, verification notes. |

A detailed map with entry points and script inventory is in
[`docs/REPOSITORY_MAP.md`](docs/REPOSITORY_MAP.md).

---

## Reproduce and verify

**Cheapest check (no model download):** recompute the headline numbers from the
checked-in CSV/JSON files.

```bash
python3 - <<'PY'
import csv, collections
rows = [r for r in csv.DictReader(open('expansion_qualification/expansion_audit_table.csv'))
        if r['method'] == 'interior_nearest']
print('interior rows:', len(rows))
print('exact:', sum(r['exact_recovery'] == '1' for r in rows))
print('endpoint changes:', collections.Counter(r['changed_anchor_codes'] for r in rows))
PY
```

**Verify the frozen codec:**

```bash
shasum -a 256 code/nes-llm/src/experiments/nf4_anchor_channel.py
# 07ce008dcabebb7ac0d4fa10c88251bf10dc9f2a7ae27dfc79bf23b8cd75b764
```

**Run the regression suite** (requires staged clean NF4 checkpoints):

```bash
cd expansion_qualification
python3 test_codec_regressions.py \
  --checkpoint /path/to/smollm2_clean \
  --model-id HuggingFaceTB/SmolLM2-1.7B \
  --revision effd688a12921b4cc83e3312b6feb579f70f9c71
```

Full commands, pinned revisions, expected outputs, and known blockers are in
[`docs/REPRODUCTION.md`](docs/REPRODUCTION.md). Metric-by-metric verification
snippets and documentation audit notes are in
[`docs/VERIFICATION.md`](docs/VERIFICATION.md).

---

## Documentation index

| Document | Purpose |
|---|---|
| [`docs/METHODS.md`](docs/METHODS.md) | Track C specification, Track A method definitions, Track B receiver contracts. |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | Full experiment index with scopes, metrics, sources, and claim boundaries. |
| [`docs/REPOSITORY_MAP.md`](docs/REPOSITORY_MAP.md) | Directory and script map; where each result lives. |
| [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) | Environment, pinned models, commands, expected outputs, blockers. |
| [`docs/VERIFICATION.md`](docs/VERIFICATION.md) | Recompute headline metrics; documentation inconsistencies found during the audit. |
| [`docs/README_FULL.md`](docs/README_FULL.md) | Archived pre-audit README, preserved verbatim. |
| [`manuscript_prep/MANUSCRIPT_DRAFT_v1.md`](manuscript_prep/MANUSCRIPT_DRAFT_v1.md) | Manuscript draft. |
| [`manuscript_prep/CLAIMS_AUDIT.md`](manuscript_prep/CLAIMS_AUDIT.md) | Claim classifications and prohibited wording. |

---

## Scope of this documentation audit

This audit changed documentation only. It did not modify research code,
experiment outputs, the frozen codec, or historical evidence directories. All
headline numbers were recomputed from checked-in JSON/CSV files; where narrative
documents disagreed with the artifacts, the artifact value is used and the
discrepancy is recorded in [`docs/VERIFICATION.md`](docs/VERIFICATION.md).
