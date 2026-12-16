# Phase 3 — iSign Pose-to-English Translation + Multilingual TTS

**Status:** 🟡 In progress — T5-small translator implemented; grounding research programme (Gates 1-5) under way
**Implementation date:** 2026-09-25 (initial pipeline) · 2026-11-30 (data preparation) · 2026-12 (T5-small swap, grounding diagnostics, pilot experiments)
**Dataset extraction:** ✅ COMPLETED (2026-10-09) — 127,237/127,237 `.pose` files on `D:`, verified
**Data audit + cleaning:** ✅ COMPLETED (2026-11-30) — full-corpus per-file scan, cleaned manifests built (see §3)
**Model swap to T5-small:** ✅ COMPLETED — pose stack + adapter feeding pretrained `google-t5/t5-small` (see §10)
**Full training:** ⏸ PAUSED at optimizer step 9,250 (epoch 2) — outputs ignored the signing; checkpoint preserved, not resumed (see §22)
**Grounding research:** ✅ Gate 1 diagnostics · ✅ Gate 2 pilot data + corrected baseline · ✅ Gate 3 5K screening · 🟡 Gate 4 20K confirmation running · ⬜ Gate 5 full-scale configuration (see §22a and [`docs/phase3/`](../phase3/))
**Test-set evaluation:** ⬜ PLANNED (test split untouched until final model selection)
**Multilingual/TTS validation:** ⬜ PLANNED (blocked on network access to download translation models)

This document describes what has actually been built and what has actually
run, distinguished explicitly as **PLANNED**, **RUNNING**, **COMPLETED**, or
**FAILED**. Nothing below claims a result that has not been produced by a
real run.

---

## 1. Executive summary

Phase 3 replaces Phase 1/2's isolated-sign CNN+BiLSTM classifier with a
sequence-to-sequence pipeline that translates full ISL *sentences* (as
continuous pose sequences from the iSign v1.1 corpus) into English text,
then into five further languages via MarianMT/NLLB, then into speech via
gTTS. Phase 1 and Phase 2 code and artifacts are untouched — Phase 3 is
entirely new code under `backend/phase3/`.

```
iSign pose sequence -> pose encoders + fusion -> adapter -> T5-small encoder-decoder -> English text
                     -> MarianMT / NLLB                                              -> target-language text
                     -> gTTS                                                         -> speech (MP3)
```

The first full training run showed that the translator produced fluent but
generic English largely independent of the input clip. Since 2026-12 the work
has been a gated research programme to make the model use the signing
(grounding), with every claim backed by controlled, source-disjoint
measurements; see §22a.

## 2. Problem definition

Given a variable-length sequence of body/hand/face pose landmarks for one
signed sentence, produce the English sentence it represents. This is an
open-vocabulary sequence-to-sequence translation problem, not a fixed-class
classification problem (that was Phase 1/2's isolated-sign task).

## 3. Dataset

**iSign v1.1** ([Dataset/ISign](../../../Datasets/ISign)):

- `iSign_v1.1.csv`: 127,237 rows of `uid,text`. **COMPLETED** — verified by
  direct inspection (`pandas.read_csv`, shape confirmed).
- Pose archive: `iSign-poses_v1.1_part_a{a,b,c,d}`, a single ~170 GB zip
  split into four raw byte chunks (`split`-style, not independent zips —
  verified by manually parsing the ZIP local file header at the start of
  `part_aa`, which decoded to a directory entry, not a complete central
  directory). Each `.pose` file is DEFLATE-compressed inside the archive
  (~1.6x expansion on decompression, verified on a real sample:
  692,719 -> 1,083,867 bytes).
- One CSV row = one `uid` = one independent `.pose` file = one English
  text target. Per project rules, samples are **never** reconstructed into
  videos and sequential UIDs are **never** concatenated.

### Extraction status: ✅ COMPLETED (2026-10-09)

The raw split-zip parts were copied to the external "My Passport" drive
(`D:\Isign data\raw`) and extracted with `archive_extractor.py` to
`D:\Isign data\extracted\poses`. The run was interrupted once and resumed
cleanly (per-file size-match skip). Verification before any deletion: the
extracted file set matches the CSV uid set exactly (127,237 present, 0
missing, 0 extra), 0 zero-byte files, a random sample parsed with
`pose_format` with 0 failures, and the full-corpus scan below parsed all
127,237 files with 0 errors. Only after that were the raw archive parts
deleted from both `C:` and `D:`; the CSV and the extracted `.pose` files
(247 GB) remain. `Phase3Settings.isign_dir`, `isign_csv` and
`data_disk_root` now default to `D:\Isign data\...` permanently (no
environment override needed). The extracted `.pose` files on `D:` are now
the only copy of the pose corpus — the source archives no longer exist
locally.

#### History: first attempt (2026-09-25/26)

A first extraction attempt targeted the external "My Passport" drive (D:)
and reached ~96/170 GB before the drive dropped the connection mid-write
(`PermissionError`, then Windows reported "The device is not ready" even
at the drive root; by the next check the drive letter was gone entirely —
`Get-Volume`/`Get-PSDrive` reported no such drive). This is a hardware/USB
failure, not a code defect, and the drive is currently being replaced.

This forced a redesign that turned out to be a real improvement. The
original plan was to concatenate the four split archive parts into one
~170 GB zip (needed because ZIP64 central-directory metadata only exists
once they're joined) and then extract ~266 GB of `.pose` files from it —
requiring ~436 GB of free space at peak. With D: gone, extraction has to
target the primary disk (356 GB free as of 2026-09-26, after the user
freed space by confirming Phase 1/2's raw datasets — INCLUDE, CISLR,
ISLTranslate, ~55 GB combined — are not read anywhere in Phase 3), which
cannot fit both a concatenated copy and the extracted output at once.

`backend/phase3/data/archive_extractor.py` now reads the four split parts
**directly**, without ever writing a concatenated copy: `MultiPartReader`
presents them as one seekable, read-only file-like object, so
`zipfile.ZipFile` can parse the ZIP64 central directory and extract members
straight from the parts. Peak disk usage drops to just the ~266 GB of
extracted output. This is covered by 9 new tests
(`tests/test_archive_extractor.py`), including a full round-trip test that
builds a real zip, splits it into three arbitrary-boundary chunks, and
verifies `zipfile` reads it correctly through `MultiPartReader` — all
passing (see §23).

Per explicit project instruction, this code only ever *creates* new files
under the extraction target; it never moves, renames, or deletes the
original archive parts — that decision is left entirely to the user.
Extraction itself is paused (not run) until a replacement drive is
available, at which point `python scripts/one_run.py --stage01` picks up
where it left off (per-file resumable: already-extracted `.pose` files are
skipped by size match). *(Superseded: extraction was completed on
2026-10-09 once the drive was available again, using exactly this
resumable path.)*

### Train/val/test split

Built by `backend/phase3/data/manifest_builder.py`. Because many UIDs share
a source video/document (e.g. `FyPkQyJWsjs--0` .. `FyPkQyJWsjs--159` are 154
consecutive sentences from one source), the split is made at the **source
group** level (UID with its trailing `-N`/`--N` index stripped), not the
row level, so no source ever appears in more than one split. Fixed seed
(42), 90/5/5 group split. **Verified on the real corpus (2026-10-10):**
6,378 groups → 5,740 / 318 / 320 groups and 115,228 / 5,780 / 6,229 rows
for train / val / test, with **0 groups shared** between any two splits.
A softer effect remains: 287 val rows (5.0%) and 168 test rows (2.7%) have
text that also appears verbatim in train (a different source group signing
the same sentence), so val/test scores are mildly optimistic relative to a
fully novel-sentence benchmark.

**Grouping correction (2026-12-16).** The `-N`/`--N` rule misses the
dictionary uid family (`<YouTube11>_w`, `_d`, `_e1`..`_e4`: a word, its
definition and its examples cut from one video), which fell back to the full
uid as its own group. `backend/phase3/data/source_groups.py` handles all
three families; under it 219 groups straddled splits (1,078 clips). The
original manifests are left unchanged so earlier runs stay reproducible;
instead 130 val and 133 test clips are quarantined
(`runs/phase3/pilot_data/quarantine_{val,test}.csv`). With the quarantine
applied, `scripts/phase3_pilot/verify_disjointness.py` confirms 0 shared
uids, source groups and raw video ids between train (full and pilot
cohorts), dev and test, and 0 byte-identical pose arrays between the 20K
cohort and dev. Without the quarantine, train and test share 122 source
videos, so **the quarantine must be applied to every reported test score.**

**Pilot cohorts (derived, never modifying the originals).** Built by
`scripts/phase3_pilot/build_pilot_manifests.py` with seed 42 and recorded
hashes: nested, stratified training cohorts tiny128 ⊂ screen5k ⊂ confirm20k
(3,562 sources in confirm20k), a source-disjoint dev cohort `dev_full`
(5,546 clips, 187 sources) and its fixed 1,000-clip subset `dev1000`
(181 sources). Pose features for these clips are cached as versioned `.npz`
files on the local SSD (`scripts/phase3_diagnostics/build_pose_cache.py`,
cache key = hash of `preprocessor.py` + `constants.py`), so pilot training
never reads the USB drive. Details: [`docs/phase3/pilot_protocol.md`](../phase3/pilot_protocol.md).

### Data pipeline (as built and run)

```mermaid
flowchart TD
    subgraph Extraction
        A["Raw split-zip parts: 4 pose + 2 video, 213 GB"] --> B["archive_extractor: MultiPartReader streams the ZIP64 archive, resumable"]
        B --> C["127,237 .pose files, 247 GB, one per uid"]
    end
    subgraph Manifest
        D["iSign_v1.1.csv: 127,237 rows of uid,text"] --> E["manifest_builder: group-level 90/5/5 split, seed 42"]
        C --> E
        E --> F["manifest_train/val/test.csv: 115,228 / 5,780 / 6,229 rows, 0 group leakage"]
    end
    subgraph Cleaning
        F --> G["pose_stats: one read per file, resumable, file_stats.csv with 127,237 rows x 12 columns"]
        G --> H["clean_manifest: drop empty text, recordings with all_valid_frac below 0.5, and train clips over 500 downsampled frames"]
        H --> I["manifest_train/val/test_clean.csv: 112,790 / 5,676 / 6,114 rows plus removed_rows.csv with a reason per row"]
    end
    I --> K["IsignDataset, PosePreprocessor, Phase3Collator (existing, unchanged)"]
```

### Data audit (measured, 2026-10-09 to 2026-11-30)

Scope of each number is stated explicitly: **full corpus** = all 127,237
files; **sample** = random sample (size given), not the whole corpus.

| Item | Result | Scope |
|---|---|---|
| Parse errors | 0 | full corpus |
| Files with more than one detected person | 0 (so the hard-fail in `load_raw` never triggers) | full corpus |
| Source fps values | 25, 29, 30 (resampling to 25 is required, not optional) | 3,000-file sample |
| Source frames per clip | mean 209, median 183, p95 437, max 2,370 | full corpus |
| Frames per clip after 25 fps resample + 2x downsample, cleaned rows | median 84, p95 196, p99 276, p99.9 474, max 883 | full corpus |
| Empty target texts | 391 (388 + 3 also bad recordings) | full corpus |
| Exact-duplicate texts | 4,305 | full corpus |
| Target length, GPT-2 tokenizer | mean 15.4, p95 27, max 92 tokens; 12 of 126,846 texts exceed 64 | full corpus |
| Bad recordings (fewer than half of landmarks usable) | 2,137 by the looser `confidence > 0` rule; 2,182 by the `confidence >= 0.5` rule used for cleaning | full corpus |
| Valid-landmark fraction by modality | body 70.5% mean (tightly 69-76%), hands 91.8%, face 98.3% | 6,000-file sample |
| Modality that fails worst in low-quality files | face in 74 of 101, hands 21, body 6 | 6,000-file sample |
| Correlation of word count with frame count | 0.495 | 3,000-file sample |
| Image dimensions | hundreds of distinct sizes (166x194 to 792x720), so only relative coordinates are meaningful | 3,000-file sample |

Body validity sits near 70% on almost every file. That is a systematic
property of the body channel (it includes `POSE_WORLD_LANDMARKS`), not
random occlusion, so body confidence is deliberately **not** used as an
exclusion criterion. Cleaning is driven by the overall valid fraction,
where face tracking failure is the dominant cause.

### Cleaning policy and length cutoff (both implemented)

- **Implemented** — `backend/phase3/data/pose_stats.py` and
  `backend/phase3/data/clean_manifest.py`. `pose_stats` records per-file
  frame counts, fps and landmark validity (overall and per modality) to
  `file_stats.csv`; its resample/downsample length formulas were checked
  against the real `PosePreprocessor` on 60 files with 0 mismatches.
  `clean_manifest` removes rows with empty text, `all_valid_frac < 0.5`
  (`BAD_RECORDING_MIN_VALID_FRAC`), and **training** clips longer than
  `TRAIN_MAX_SRC_LENGTH = 500` downsampled frames, and writes
  `manifest_{split}_clean.csv` (with a `src_length` column),
  `removed_rows.csv` (every removed uid with its reason: `empty_text`,
  `bad_recording`, `over_length_cutoff`, or a `+` combination) and
  `clean_summary.json`. Splits are inherited, so removal cannot introduce
  group leakage. The raw data and original manifests are never modified.
- **Result** — 2,657 rows removed (388 empty text only, 2,179 bad
  recording only, 3 both, 87 over-length train clips); 124,580 kept:
  **112,790 train / 5,676 val / 6,114 test**.
- **Long clips are not split.** Each row pairs one clip with one full
  sentence and the corpus has no word-level timestamps, so cutting a clip
  would leave a partial signing paired with the full sentence and teach the
  model to invent words. Only whole clips are dropped, and only from the
  training split (87 clips, 0.08% of cleaned train). Validation and test
  keep every clip that passes the quality filters (their longest are 647
  and 720 frames), so reported scores are not flattered by the cutoff.
  Length-bucketed batching is implemented (§12). Measured on the 8 GB
  GPU with bf16 and gradient checkpointing: a worst-case batch of 32 clips
  at 500 frames peaks at about 2.5 GB, so the cutoff is not memory-bound.

## 4. Data format (verified against a real file)

```python
Pose.header.components = [
    POSE_LANDMARKS (33 pts), FACE_LANDMARKS (468 pts),
    LEFT_HAND_LANDMARKS (21 pts), RIGHT_HAND_LANDMARKS (21 pts),
    POSE_WORLD_LANDMARKS (33 pts),
]  # 576 points total, format XYZC
pose.body.data.shape        # (T, 1, 576, 3)  numpy.ma.MaskedArray
pose.body.confidence.shape  # (T, 1, 576)
pose.body.fps               # 25 (verified on sample; general code still
                             #     resamples if a file's fps differs)
```

Component slices are computed **from the header actually read from each
file** (`get_component_slices()`), never assumed as fixed offsets.

## 5. Segment-level training formulation

Each manifest row is treated as one independent training example: one
`.pose` file -> one English sentence. No temporal stitching across rows, no
cropping to a fixed frame count — the collator dynamically pads each batch
to its own longest sample.

## 6. Input representation

| Modality | Points | Coord dim | Validity dim |
|---|---|---|---|
| Body (`POSE_LANDMARKS` + `POSE_WORLD_LANDMARKS`) | 66 | 198 | 66 |
| Hands (`LEFT_HAND_LANDMARKS` + `RIGHT_HAND_LANDMARKS`) | 42 | 126 | 42 |
| Face (68-point subset of `FACE_LANDMARKS`) | 68 | 204 | 68 |

## 7. Face landmark selection

Exactly the 68 indices specified in `backend/phase3/constants.py`
(`FACE_LANDMARK_INDICES`, flattened as eyes -> eyebrows -> nose -> lips ->
jaw). Enforced by assertions at import time and by
`backend/phase3/tests/test_constants.py`: 68 unique indices, all in
`[0, 467]`, none of the iris landmarks `468`-`477`.

## 8. Preprocessing (`backend/phase3/data/preprocessor.py`)

![Preprocessing pipeline](../diagrams/png/03_preprocessing_pipeline.png)

1. **Extract named components** — by name from the file's own header.
2. **FPS normalization** — validity-aware interpolation of coordinates and
   confidence to 25 FPS (identity when the source is already 25 FPS). When
   both neighbouring source frames are valid the point is linearly
   interpolated; when only one is valid the nearer valid frame is copied if
   it is the closer neighbour; otherwise the point is invalid. Undetected
   points (zero-filled by MediaPipe) are never blended into real positions.
   55.6% of clips are 29 fps, and the earlier plain interpolation corrupted
   2.8% of hand points (median error 0.37 shoulder widths); fixed
   2026-12-16 with regression tests.
3. **Confidence/validity mask** — `confidence >= 0.5`.
4. **Spatial reference** — per-frame shoulder midpoint (landmarks 11, 12).
   Image-space reference/scale is shared across body-image, hands, and
   face; world-space reference/scale (from `POSE_WORLD_LANDMARKS`) is
   computed separately and applied only to the world-space body channel —
   image and world coordinates are never mixed. Degenerate frames
   (missing shoulder, or scale `< 1e-6`) are forward-filled then
   back-filled from the nearest valid frame.
5. **Spatial normalization** — `(point - ref) / scale`.
6. **Confidence masking** — invalid points zeroed; the validity mask is
   carried forward as a *separate* tensor into the model (never discarded).
7. **Temporal downsampling** — factor 2, mask-aware pooling: both frames
   valid -> average; one valid -> use it; neither valid -> zero. Odd-length
   sequences keep their final real frame verbatim rather than averaging it
   against a synthetic zero frame (`T=101 -> 51`, verified by test).

## 9. Modality encoders + fusion

Each modality: `Linear(coord_dim -> 128) + Linear(valid_dim -> 128)` (summed,
not concatenated — a documented design choice so validity acts as an
additive prior rather than doubling dimensionality) -> `LayerNorm` ->
`Dropout(0.1)`. Modality dropout (training only, p=0.1, drops exactly one
of {body, hands, face} per sample, never zero and never more than one) is
applied before fusion. Fusion: `concat(384) -> Linear(384 -> 384) ->
LayerNorm -> Dropout(0.1)`. No positional encoding is added on the pose
side: T5's relative position bias supplies position information.

```mermaid
flowchart LR
    B["body coords T×198 + valid T×66"] --> BE["Linear→128 + Linear→128, sum, LayerNorm, Dropout"]
    H["hands coords T×126 + valid T×42"] --> HE["Linear→128 + Linear→128, sum, LayerNorm, Dropout"]
    F["face coords T×204 + valid T×68"] --> FE["Linear→128 + Linear→128, sum, LayerNorm, Dropout"]
    BE --> MD["modality dropout p=0.1, train only"]
    HE --> MD
    FE --> MD
    MD --> FU["concat 384 → Linear 384→384 → LayerNorm → Dropout"]
    FU --> TB["optional temporal blocks (variant), §10"]
    TB --> AD["adapter: Linear 384→512 → LayerNorm (gain = T5 embedding std) → Dropout"]
    AD --> T5["T5-small encoder (inputs_embeds)"]
```

## 10. Translator: pose adapter + pretrained T5-small (implemented)

`backend/phase3/models/translator.py` (`Phase3Translator`):

- The fused pose frames (384-d) pass through `PoseAdapter`
  (`Linear 384 -> 512 -> LayerNorm -> Dropout`, LayerNorm gain initialised to
  the standard deviation of T5's input embeddings so pose frames arrive on
  the scale T5 was trained on) and enter the **T5-small encoder** as
  `inputs_embeds` with the source padding mask as attention mask.
- The **T5-small decoder** (`google-t5/t5-small`, d_model 512, 6+6 layers,
  relative position bias) generates English; decoding starts from the pad
  token (id 0) and ends with EOS (id 1). Logits come from T5's tied
  `lm_head` with T5's `d_model^-0.5` rescaling.
- Nothing is frozen. The pose side (encoders, fusion, optional modules,
  adapter) and T5 are separate optimizer parameter groups (§12).
- **60,945,024 parameters** in the baseline (438,400 pose-side), measured.

**Configurable variants (`ModelVariant`).** The default reproduces the
baseline module tree exactly, so baseline checkpoints load unchanged
(covered by test). Optional modules are created after the pose stack, so
pose-side initialisation is identical across variants for a given seed.

| Field | Values | Effect |
|---|---|---|
| `temporal_blocks`, `temporal_kernel`, `temporal_dropout` | 0 (default) / N, odd kernel (5), 0.1 | `backend/phase3/models/temporal.py`: N mask-aware residual blocks `LayerNorm -> Conv1d(384, k, stride 1) -> GELU -> Dropout` between fusion and adapter, padded frames zeroed before and after every block, resolution preserved. 2 blocks add 1.48M parameters. |
| `align_mode` | `none` (default), `shared_t5`, `frozen_text` | Training-only pose-text InfoNCE on the masked-mean-pooled T5 encoder states (`backend/phase3/models/alignment.py`). `shared_t5` encodes the target text with the same T5 encoder (in-batch negatives, identical texts masked out); `frozen_text` projects pose states into a precomputed frozen all-MiniLM-L6-v2 space with a full-cohort candidate bank and near-duplicate masking. Inference never uses target text. |

Current lead from the controlled experiments (§22a): `align_mode="shared_t5"`
(InfoNCE weight 0.5, temperature 0.07, both reference values rather than
tuned). Temporal blocks are inconclusive at 5K clips and are being retested
at 20K.

## 11. Tokenizer

`backend/phase3/data/tokenizer.py` wraps `T5TokenizerFast` (SentencePiece,
32,100 ids; T5's embedding matrix is padded to 32,128, which is harmless).
T5 has no BOS token, so the decoder start token is pad (id 0); EOS is id 1.
Targets over 64 tokens are truncated with a logged warning and EOS is kept.
Target lengths under the T5 tokenizer (cleaned train): 5 / 11 / 16 / 21 / 29
tokens at the 5th / 25th / 50th / 75th / 95th percentiles
(`runs/phase3/pilot_data/provenance.json`).

## 12. Training strategy

Full-run trainer (`backend/phase3/training/trainer.py`): AdamW
(`betas=(0.9, 0.98)`, `eps=1e-8`, `weight_decay=0.01`) with two parameter
groups: pose side peak LR `1e-3` (trained from scratch), T5 peak LR `1e-4`
(pretrained, nudged gently). Linear warmup then inverse-square-root decay
(`backend/phase3/training/scheduler.py`), stepped once per optimizer
update. **bf16** autocast (T5 overflows in fp16, so no GradScaler), gradient
checkpointing on T5, gradient accumulation, clipping at norm 1.0, label
smoothing 0.1, length-bucketed batching
(`backend/phase3/data/batch_sampler.py`) to keep padding low.

Controlled pilot trainer (`backend/phase3/training/pilot.py`, used for all
Gate 2-4 experiments): same optimizer, LRs, schedule family, precision,
clipping and smoothing, but a fixed optimizer-step budget with warmup = 6%
of the budget, physical batch 32 (31 in-batch negatives for InfoNCE),
cached features, every RNG seeded, accumulation groups allowed to span
epochs, separate logging of smoothed training CE, alignment loss and the
gradient norm each loss sends into the encoder output, unsmoothed dev NLL
under grounding interventions on a fixed schedule, model-only snapshots at
chosen steps, and optional thermal throttling (`step_sleep_s`,
`cpu_threads`) that changes wall time but not the optimization trajectory.
Each run writes `experiment.json` (git state, config, parameter counts,
cache schema, summary), `dev_curve.csv` and `train_log.csv`.

## 13. Checkpointing

`Trainer.save_checkpoint()` persists model/optimizer/scheduler/scaler
state, epoch, global step, best validation BLEU-4, the full architecture
and tokenizer fingerprint, and Python/NumPy/Torch/CUDA random state.
`load_checkpoint()` refuses (raises `HardStopError`) to load a checkpoint
whose vocab size, `d_model`/layer counts, or tokenizer special-token IDs
don't match the current model — verified by test
(`test_checkpoint_rejects_incompatible_vocab`).

## 14. Resume strategy

![State machine](../diagrams/png/07_resume_state_machine.png)

`scripts/one_run.py` persists `PENDING/RUNNING/COMPLETED/FAILED` per stage
to `runs/phase3/{run_id}/state.json`. A stage marked `COMPLETED` is only
skipped after its expected artifacts are re-verified to exist; if
verification fails it is re-run rather than trusted blindly. A `FAILED`
stage stops the entire pipeline — no later stage runs until it is fixed.
Stage 07 (full training) separately checkpoints every epoch (`last.pt`) so
`--stage07 --resume` continues from the last completed epoch, not from
scratch.

## 15. GPU strategy

`Phase3Settings.device` auto-detects CUDA (`torch.cuda.is_available()`).
**Environment:** training and any CUDA work must run in the `ml_cuda` conda
environment (torch 2.5.1 with CUDA; RTX 4060 Laptop GPU, 8.6 GB VRAM). The
`base` environment has a CPU-only torch build, so under `base` the device
auto-detection returns `cpu` — this overrides the "always activate `base`"
step in `MDs/RULES.md` §1 for Phase 3 training. `Trainer.__init__` **hard-stops** (`HardStopError`) if CUDA is unavailable
— training is never silently downgraded to CPU (verified by test
`test_trainer_hard_stops_without_cuda`). Lighter stages (tokenizer
construction, manifest building, archive extraction) run on CPU, which is
appropriate for I/O-bound or non-GPU work.

## 16. Memory strategy

`IsignDataset` opens and preprocesses exactly one `.pose` file per
`__getitem__` — the corpus is never bulk-loaded. `Phase3Collator` pads
each batch to that batch's own longest sample, never to a global dataset
maximum. The 247 GB extracted pose corpus was written incrementally
(`backend/phase3/data/archive_extractor.py` reads the split archive parts
directly via `MultiPartReader`, never materializing a ~170 GB concatenated
intermediate copy — see §3) and lives on the external `D:` drive
(`D:\Isign data\extracted`); the location is a single config value
(`Phase3Settings.data_disk_root`) and can be pointed at another disk
without any other code change. The primary disk has about 377 GB free, so
an internal copy of the corpus would fit if the external drive proves
unreliable (see §24).
`Trainer` logs RAM (`psutil`) and VRAM
(`torch.cuda.memory_allocated/reserved`) periodically during training and
on any hard-stop, and treats CUDA OOM as a hard stop with a full error
dump (stage, batch shapes, memory, traceback, config) — never a silent
batch-size reduction or CPU fallback.

## 17. Evaluation

**Translation metrics** (`backend/phase3/evaluation/evaluator.py`):
BLEU-1/2/3/4 (`sacrebleu` `BLEU` class, 13a tokenisation), ROUGE-L
(`rouge_score`), WER (`jiwer`), average generated length, EOS-completion
rate and max-length hit rate; beam search (beam 4, length penalty 1.0,
max 64). No "accuracy" metric. The pilot evaluator also reports chrF2.

**Grounding evaluation** (`backend/phase3/evaluation/grounding.py`,
`scripts/phase3_pilot/evaluate_pilot.py`). Translation scores alone cannot
show whether the output depends on the signing, so every pilot checkpoint
is also measured on the fixed source-disjoint `dev1000` cohort:

- **Teacher-forced NLL panel**: unsmoothed NLL of the true sentence given the
  true clip (D0) versus intervened inputs: a wrong clip (unrestricted,
  length-matched from another source, and length-close from the *same*
  source), zeroed or constant pose, permuted or time-reversed frames, each
  modality removed at the input or at its embedding, and a constant adapter
  output. Gaps carry 95% bootstrap CIs clustered by source video.
- **Retrieval** on a fixed pool (30 sources x 10 clips): likelihood PMI
  (log P(y_j | x_i) minus the pool-marginal) and shared-T5 embedding cosine,
  R@1/5/10 and MRR over all candidates, same-source candidates, and
  same-source length-controlled candidates.
- **Generation health**: beam-4 and greedy BLEU-1/4, chrF, ROUGE-L, distinct
  outputs, repeated-trigram rate, length ratio, EOS and cap-hit rates, most
  frequent outputs.
- **Length-matched re-pairing test** on generated outputs and
  **input-independent controls** (e.g. a random training sentence of matched
  length), so content gains are separated from length effects.
- **chrF decomposition** (`scripts/phase3_pilot/analyze_chrf.py`): character
  precision/recall, word-level precision/recall, genericness, a
  length-truncation control and same-clip qualitative tables.

## 18. Multilingual architecture

![Multilingual pipeline](../diagrams/png/09_multilingual_pipeline.png)

English needs no translation model. Dutch/Hindi/Spanish/French/German use
`Helsinki-NLP/opus-mt-en-{nl,hi,es,fr,de}`; Marathi has no dedicated
Helsinki-NLP `en->mr` model, so it falls back to `facebook/nllb-200-
distilled-600M` (FLORES code `mar_Deva`). Models are lazy-loaded on first
use and cached per-process — never reloaded per call. TTS via `gTTS`.

## 19. Inference

![End-to-end system](../diagrams/png/10_end_to_end_system.png)

`backend/phase3/inference/session.py` + `pipeline.py` implement
START/STOP-session -> preprocessing -> encode -> beam-search decode ->
translate -> synthesize, measuring and reporting per-stage latency
(preprocessing/encoder/decoder/translation/TTS/total). **"Real-time" is
never claimed without a measurement** — no end-to-end latency numbers
exist yet, because no model has been selected for deployment. Automatic sentence-boundary detection is explicitly out of
scope. Live webcam -> pose capture is *not* implemented in this phase —
`Session.stop()` takes an already-captured `.pose` file (a recording, or a
future capture bridge); Phase 1's MediaPipe extractor produces a different,
flattened 130-value format for the isolated-sign classifier and is not
reused here.

## 20. Model parameter count — COMPLETED (measured)

**60,945,024 parameters** for the T5-small baseline (`Phase3Translator`,
measured 2026-12-16), of which 438,400 are pose-side (modality encoders,
fusion, adapter). Two temporal blocks add 1,476,864. The superseded
from-scratch Transformer had 34,925,394 (2026-09-25).

## 21. Pre-training validation — COMPLETED

Stage 05's synthetic-data checks passed on real hardware (RTX 4060 Laptop
GPU). Architecture sanity checks for the variants (2026-12-16): padding
invariance of the temporal blocks with garbage padding, temporal order
sensitivity, receptive field, gradient flow into every new module,
baseline state-dict compatibility, identical pose initialisation across
variants, and memorisation of 128 clips (train CE 0.29 baseline / 0.17 with
temporal blocks after 1,200 steps). Test suite: **144 passed** on the GPU
(`backend/phase3/tests/`).

## 22. Actual training results

**Full run (paused).** Run `phase3_dev_prep` trained on the full cleaned
train split to optimizer step 9,250 (epoch 2). Generated sentences were
fluent but generic and largely independent of the input. The run is paused,
and `runs/phase3/phase3_dev_prep/checkpoints/last.pt` is preserved
unmodified (sha256 `0f2e88ff...f7e6`, read-only copy outside OneDrive). On
`dev1000`: NLL 3.857, chrF 13.76.

## 22a. Grounding research programme

Reports with full tables, CIs and caveats are in
[`docs/phase3/`](../phase3/). Summary of measured results:

**Gate 1: diagnostics on the step-9,250 checkpoint**
([report](../phase3/diagnostics_step9250_report.md)).
- Clip length explains roughly 40-55% of the earlier "shuffled clips score
  worse" gap. A residual content effect remains (BLEU-1 +0.87
  [0.35, 1.41], chrF +0.66 [0.32, 0.98] against length-matched re-pairing).
- Teacher-forced NLL rises by only 0.072 [0.048, 0.102] nats/token for a
  length-matched wrong clip, and by 0.015 for a same-source clip; a constant
  adapter output costs 1.131. Near-invariance to time reversal (+0.003)
  shows weak temporal sensitivity, not a literal bag-of-frames model. The
  face stream is non-discriminative; adapter magnitude matches T5's
  embedding scale, so a magnitude mismatch is not supported.
- A random length-matched training sentence scores chrF 13.60 against the
  model's 13.83.

**Gate 2: pilot data and corrected baseline**
([report](../phase3/gate2_report.md)). Grouping corrected and quarantine
applied (§3), validity-aware resampling fixed (§8), nested pilot cohorts and
SSD cache built, physical batch 32 measured to fit (peak about 3 GB). The
5K-clip baseline matches the full-data step-9,250 checkpoint on every
grounding measure.

**Gate 3: 5K screening, 4,000 steps, seed 42**
([report](../phase3/gate3_report.md)).

| | E0 baseline | E1 temporal | E2 shared-T5 InfoNCE | E2b frozen-text InfoNCE | E3 temporal + E2 |
|---|---:|---:|---:|---:|---:|
| Same-source wrong-clip NLL gap | 0.012 | 0.013 | 0.057 | 0.026 | 0.040 |
| Length-matched wrong-clip NLL gap | 0.061 | 0.057 | 0.113 | 0.072 | 0.113 |
| PMI retrieval MRR | 0.064 | 0.069 | 0.105 | 0.088 | 0.101 |
| chrF | 13.80 | 13.80 | 13.21 | 13.87 | 13.53 |
| BLEU-1 | 11.24 | 10.13 | 12.45 | 11.63 | 11.90 |
| Distinct outputs (of 1,000) | 224 | 176 | 652 | 522 | 590 |

Across seeds 42/43/44, E2 beats E0 on every grounding measure and on BLEU-1
in 3/3 seeds and is lower on chrF in 3/3 seeds. The chrF drop is entirely
lower character recall (95% CIs exclude zero); character precision is
slightly higher. E0's outputs are longer and more repetitive, and truncating
E0's outputs to E2's lengths puts E0 below E2. Source-aware hard negatives
(E4) showed no demonstrated benefit. A larger grounding gap is not by
itself evidence of better translation; absolute translation quality is
still close to the input-independent control.

**Gate 4: 20K confirmation (running).** E0 and E2 at 16,000 steps (the same
number of passes over the data as Gate 3), with snapshots at 4K/8K/12K/16K
for equal-step and equal-epoch comparisons. E1/E3 are run only if the
E0/E2 results justify them. Full-data training is not started.

## 23. Experiment history

| Date | Event | Result |
|---|---|---|
| 2026-09-25 | `.pose` file format inspection (manual header parse of the split zip) | Confirmed: 5 named components, 576 total points, fps=25 |
| 2026-09-25 | `pytest backend/phase3/tests/ -v` | **69/69 passed** |
| 2026-09-25 | Stage 04 (tokenizer) | vocab_size=50258, 1 special token added |
| 2026-09-25 | Stage 05 (model construction + validation) | 34,925,394 params; all synthetic-data checks passed on CUDA+FP16 |
| 2026-09-25 | Stage 01/02 (archive extraction, attempt 1, targeting D:) | **FAILED** — external drive disconnected at ~96/170 GB |
| 2026-09-26 | D: confirmed fully gone (`Get-Volume`/`Get-PSDrive` report no such drive) | Extraction target redesigned around the primary disk |
| 2026-09-26 | `archive_extractor.py` rewritten: `MultiPartReader` reads the split parts directly, no concatenated copy | `pytest backend/phase3/tests/ -v` — **78/78 passed** (9 new tests, incl. a full zip-split-and-reassemble round trip) |
| 2026-09-26 | Extraction paused by user decision, pending a replacement external drive | Superseded by the 2026-10-09 run below |
| 2026-10-09 | Raw archives copied to `D:\Isign data\raw`, then extracted with `archive_extractor.py` (one unexplained process death at 18,000 files, resumed) | **127,237/127,237 `.pose` files**, 0 zero-byte, 0 missing/extra vs the CSV |
| 2026-10-09 | Raw archive parts deleted from `C:` and `D:` after verification | CSV and extracted poses kept |
| 2026-10-09/10 | Full-corpus scan (every file parsed) and sampled per-modality scan | 0 parse errors, 0 multi-person, 2,137 low-confidence files; body ~70% / hands ~92% / face ~98% valid (6,000-file sample) |
| 2026-10-10 | `manifest_builder.build_manifest()` run on the extracted corpus | 115,228 / 5,780 / 6,229 rows; 0 groups shared across splits |
| 2026-11-30 | `pose_stats` per-file scan (3 sessions: stopped by user, then the external drive disconnected, then completed) | `file_stats.csv`, 127,237 unique rows, 0 empty cells |
| 2026-11-30 | `clean_manifest` run (quality filters, then the 500-frame training-only cutoff) | 124,580 rows kept (112,790 / 5,676 / 6,114); 2,657 removed incl. 87 over-length train clips |
| 2026-11-30 | `pytest backend/phase3/tests` under `ml_cuda` | **96/96 passed** (78 existing + 18 new for `pose_stats` and `clean_manifest`) |
| 2026-12-05 | T5-small translator with pose adapter, bf16, length-bucketed batching (`321ea32`) | Implemented |
| 2026-12-08 | BLEU-1..4 via the sacrebleu `BLEU` class (`fdbca72`); 5,000-sample smoke test | `smoke_test_final.pt` |
| 2026-12-09 | Full run `phase3_dev_prep` | Paused at step 9,250 (epoch 2): generic, weakly grounded output |
| 2026-12-16 | Gate 1 diagnostics (length-matched re-pairing, NLL panel, controls, decoding, data integrity) | Weak grounding confirmed; resampling bug found |
| 2026-12-16 | Gate 2: grouping fix + quarantine, pilot cohorts, SSD cache, corrected baseline | 5K baseline matches step-9,250 on grounding |
| 2026-12-16 | Gate 3: E0-E4 at 5K, seeds 42-44 for E0/E2 | Shared-T5 InfoNCE (E2) retained as lead; chrF regression traced to character recall |
| 2026-12-16 | `pytest backend/phase3/tests` on GPU | **144 passed** |
| 2026-12-16 | Source-disjointness verification (train/dev/test, with quarantine) | 0 shared uids, groups, video ids; 0 duplicate pose arrays |
| 2026-12-16 | Gate 4 started: E0 and E2 on 20K, 16,000 steps, throttled | Running |

## 24. Known failures

- External data-disk ("My Passport", `D:`) dropped its connection during
  the pose-archive concatenation (`PermissionError`, then Windows reported
  "The device is not ready" even for the drive root for several seconds;
  by the next check the drive letter no longer existed at all). This is a
  hardware/USB-connection issue outside this codebase's control; the drive
  is being replaced. A related code defect was found and fixed during
  this: `Phase3Settings.ensure_dirs()` originally tried to create the
  data-disk directories unconditionally at import time, which broke
  *every* Phase 3 import (including tokenizer/model code with no dataset
  dependency) whenever the data disk was unavailable. Fixed to treat
  data-disk directories as
  best-effort (logged warning, not a hard import-time failure); only the
  primary-disk run/checkpoint/diagram directories are still required.
- **Second external-drive disconnect (2026-11-30).** During the `pose_stats`
  scan hand-off the "My Passport" drive disappeared from Windows (only the
  internal disk was listed). After it was reconnected, all 127,237 pose
  files, the manifests and the 20,931 rows already scanned were verified
  intact. A scan restart attempted while the drive was absent never ran
  (its log file lived on `D:`), yet the background wrapper reported exit
  code 0 and the scan was wrongly reported as finished. Lesson recorded:
  after any background run, verify the output artifact (row count, unique
  uids) rather than trusting the exit status. `pose_stats` appends as it
  goes and resumes by skipping uids already in `file_stats.csv`, so
  interruptions cost nothing.
- One extraction process died without a traceback at 18,000 files on
  2026-10-09 (no crash dump, antivirus log entry or disk error found; cause
  not established). Resuming skipped the 19,746 completed files and finished.

## 25. Final metrics

Not available: no model has been selected and the test split has not been
scored. Pilot numbers are on the source-disjoint dev cohort and use the
corrected source-group split; they must not be compared with published
iSign results on random splits.

## 26. Final architecture diagram

```mermaid
flowchart TD
    A["iSign .pose file"] --> B["named-component extraction"]
    B --> C["validity-aware resample to 25 fps"]
    C --> D["confidence mask 0.5, shoulder-relative normalisation"]
    D --> E["mask-aware 2x temporal pooling"]
    E --> F["body / hands / face encoders → 128 each, modality dropout"]
    F --> G["fusion 384 → 384"]
    G --> H["optional temporal Conv1D blocks (variant)"]
    H --> I["adapter 384 → 512"]
    I --> J["T5-small encoder (inputs_embeds)"]
    J --> K["T5-small decoder → beam search"]
    J -. "training only (variant)" .-> L["pose-text InfoNCE vs T5-encoded target text"]
    K --> M["English text"]
    M --> N["MarianMT / NLLB → Hindi, Marathi, Dutch, Spanish, French, German"]
    N --> O["gTTS → MP3"]
```

Diagrams 01, 03, 04, 05, 06 and 08 in `docs/diagrams/` were updated on
2026-12-16 for the T5-small architecture and the validity-aware resampling,
and re-rendered with `@mermaid-js/mermaid-cli` 12.2.0 (PNG at 2x on white).
Sources are in `docs/diagrams/mmd/`, rendered images in `docs/diagrams/png/`.

## 27. Limitations

- The only full-corpus run was paused at step 9,250 with weakly grounded
  output; no configuration has yet been confirmed at full scale (Gate 5).
- Translation quality on dev is still close to an input-independent
  baseline. The contrastive lead improves grounding measures but lowers chrF
  (character recall); whether grounding gains become translation gains at
  larger scale is the open question for Gates 4-5.
- Temporal modelling, optimisation choices (separate LRs, partial freezing,
  staged pretraining, longer training) and dataset scale remain open
  hypotheses, not settled findings.
- The z (depth) channels carry almost no signal, the face stream is
  non-discriminative under the current normalisation, and 2x pooling
  shortens wrist trajectories by about 21%; face-local normalisation,
  2D-only input, wrist-relative hands and validity-aware velocity are
  queued secondary experiments.
- The extracted pose corpus exists only on one external USB drive (the raw
  archives were deleted after verification); there is no second copy.
- Per-modality validity statistics (§3) come from a 6,000-file sample, not
  the full corpus; the per-file `file_stats.csv` now covers every file and
  can replace them.
- Target-length statistics in §3's audit table use the GPT-2 tokenizer;
  T5 token counts are in §11.
- Marathi translation relies on a large (600M-param) fallback model since
  no dedicated Helsinki-NLP `en->mr` MarianMT model exists.
- Live webcam capture is not wired into the inference session in this
  phase (see §19).
- Sequence-length and target-token-length statistics in Stage 03 are
  computed from a random *sample* of the training split (documented as
  such in the stage's own output), not a full 127K-row scan, to keep
  dataset-validation fast.
