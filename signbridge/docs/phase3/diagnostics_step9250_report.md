# Phase 3 Gate 1 diagnostic report: baseline checkpoint at step 9,250

Date 2026-12-16. All numbers measured in this session unless labelled. Artifacts:
`signbridge/runs/phase3/diagnostics_step9250/` (git-ignored). Scripts: `signbridge/scripts/phase3_diagnostics/`.

## A0. Baseline snapshot

- Git HEAD `fdbca72` on `main` plus the five uncommitted resume/limit files (diff saved in `a0_snapshot/`).
- Checkpoint `runs/phase3/phase3_dev_prep/checkpoints/last.pt`: epoch 2, global step 9,250,
  sha256 `0f2e88ff...f7e6`. A read-only copy is in `C:/Users/Deep/signbridge_local/baseline_step9250/`
  (hash verified identical). Not resumed, not overwritten.
- Manifest hashes recorded (`a0_snapshot/sha256.txt`). Env `ml_cuda`: torch 2.5.1+cu121,
  transformers 5.17.0, sacrebleu 2.6.0, pose_format 0.15.0.
- Offline tests: 106 passed before changes; 109 after the resampling fix (+3 regression tests).
- Old shuffle scripts, predictions and logs recovered into `recovered_shuffle_ablation/`.
- Data contract: processed length equals manifest `src_length` for 1,000/1,000 val clips; labels are
  `target_ids[:, 1:]` with the T5 start token (pad id 0) only as decoder input; the decoder start is
  not masked (mask is built from lengths, not ids); EOS is kept on truncation. Batched versus
  single-clip NLL differ by at most 2.3e-5 nats (sum over a clip): padding does not leak.
- The 64-clip overfit script is not in the repo. Its reported loss of 0.0009 is impossible under
  epsilon 0.1 label smoothing (the floor is about 1.4 nats per token), so it used another loss and is not
  comparable with training loss.
- Split: code-confirmed source-group split (`manifest_builder.py`); 0.4% of val videos appear in
  train (uids without a numeric suffix fall back to the full uid as group).

## A1. Length-matched re-pairing of the saved 1,000 beam predictions

Re-pairing within 100 rank bins of `src_length` (mean |length difference| 1.67 frames, p95 4),
never with a clip from the same source video, 1,000 permutations. Effect = matched minus null mean.
CIs from a cluster bootstrap over 202 source videos.

| Metric (sacreBLEU 13a / chrF2 / rougeL F1) | Matched | Unrestricted null effect | Length-matched null effect [95% CI] |
|---|---:|---:|---:|
| BLEU-1 | 12.15 | +1.46 | +0.87 [0.35, 1.41] |
| BLEU-4 | 0.33 | +0.11 | +0.10 [-0.03, 0.27] |
| chrF | 13.83 | +1.49 | +0.66 [0.32, 0.98] |
| ROUGE-L (0-1) | 0.0792 | +0.0124 | +0.0083 [0.0043, 0.0122] |

Clip length explains roughly 40-55% of the old shuffle gap. On the 620 clips that have a same-video
neighbour of similar length, BLEU-1 is 10.71 (other video) -> 11.24 (same video) -> 11.59 (true clip).

## A2. Teacher-forced conditional NLL (unsmoothed, nats/token, 1,000 clips, fp32)

Positive delta = the true input lowers NLL. CIs: cluster bootstrap over source videos. D1/D2/D5 are
consistent across seeds 0/1/2 (seed 0 shown).

| Condition | NLL | Delta [95% CI] | True input better |
|---|---:|---:|---:|
| D0 matched | 3.832 | - | - |
| D1 wrong pose, unrestricted | 3.952 | +0.121 [0.094, 0.150] | 75% |
| D2 wrong pose, length-matched, other video | 3.903 | +0.072 [0.048, 0.102] | 69% |
| D2s wrong pose, length-close, **same video** (n=620) | 3.884 | +0.015 [0.011, 0.020] | 60% |
| D3 zero coordinates, validity kept | 4.222 | +0.390 | 83% |
| D4 one valid frame repeated | 4.745 | +0.913 | 92% |
| D5 frames randomly permuted | 3.861 | +0.029 [0.024, 0.035] | 70% |
| D5r time reversed | 3.835 | **+0.003** [0.002, 0.004] | 57% |
| D6 hands removed at input / embedding dropped | 4.018 / 3.848 | +0.187 / +0.017 | 81% / 62% |
| D7 face removed at input / embedding dropped | 3.835 / 3.830 | +0.003 / -0.002 (n.s.) | 52% / 46% |
| D8 body removed at input / embedding dropped | 3.901 / 3.835 | +0.069 / +0.004 (n.s.) | 73% / 54% |
| D9 = D10 constant representation | 4.962 | +1.131 | 97% |

On the same 620-clip subset: D0 3.868, D2 3.957 (+0.089), D2s 3.884 (+0.015). The D2 gap shrinks
with clip length (by quartile: 0.129, 0.092, 0.074, 0.031). D9 equals D10 exactly by construction:
self-attention over identical vectors returns that vector at any length, so this model cannot read
sequence length from a constant input; length cues must come from content.

## A3. Input-independent controls (same 1,000 clips, fitted on train only)

| Rule | BLEU-1 | BLEU-4 | chrF | ROUGE-L |
|---|---:|---:|---:|---:|
| Model, beam 4 | 12.15 | 0.33 | 13.83 | 0.079 |
| Random train reference from the same length decile (10 seeds) | 10.43 | 0.10 | 13.60 | 0.053 |
| Random train reference (10 seeds) | 9.75 | 0.08 | 12.65 | 0.051 |
| Constant "Let me tell you about it." | 6.00 | 0.14 | 6.49 | 0.025 |

## A4. Decoding

100 clips, same encoder outputs: custom greedy equals Hugging Face greedy on 100/100; custom beam
equals HF beam on 62/100 with matching metrics (BLEU-1 14.2 vs 15.2, chrF 13.7 vs 13.4), consistent
with length-normalisation differences rather than a bug. Greedy decoding degenerates: 47% of clips
produce "The BJP has a strong strong strong ..." to the 64-token cap; beam search hides this.

## B2-B3. Pose integrity (1,000 train clips stratified by length decile)

- 55.6% of clips are 29 fps (corpus: 69,490 of 127,237 files), so FPS resampling runs on most data.
- **Bug found and fixed**: `_resample_fps` interpolated zero-filled undetected points and their
  confidence linearly; 2.8% of valid hand points (in 53% of clips) came out "valid" but dragged toward
  the image origin, median error 0.37 shoulder widths. Now validity-aware (interpolate only between
  valid frames, else nearest valid frame or invalid); error after fix 0.0. Cache key changes with it.
- Shoulder scale is stable in iSign: per-clip CV median 3.6%, p99 9%; frames under half the median
  essentially absent. Normalized hand |x|,|y| p99 0.9 shoulder widths, max 3.9. No NaN/Inf.
- Image x,y are pixels; z is MediaPipe's normalised depth. After dividing by a pixel shoulder width,
  z is about 0.004 at p99: a third of the coordinate channels carry almost nothing.
- Missing hands: median longest right-hand gap 2 processed frames, p95 10; both hands missing in
  >12% of frames for 5% of clips.
- Pair pooling (25 -> 12.5 fps) reduces wrist path per 25 fps frame by about 21% (0.057 -> 0.045).

## B4. Interface

- Adapter output frame norm 497 vs T5 token-embedding norm median 514: scale is matched.
- Face stream is constant: pooled cosine across clips 0.999, between-clip variance 0.15% of total;
  its output is dominated by the validity projection (norm 35 vs 22 for coordinates) and face points
  expressed in shoulder units barely move.
- Pooled clip vectors after the T5 encoder: mean pairwise cosine 0.83, between-clip variance about 10%.
- One-batch gradients reach every group (no None); relative gradient sizes unremarkable.

## Hypotheses

| ID | Verdict | Evidence |
|---|---|---|
| H1 language shortcut | **Supported** | A realistic-but-wrong pose costs only 0.07 nats/token; random length-matched train sentences reach chrF 13.60 vs 13.83; greedy collapses |
| H2 damaged inputs | Partly; minor | Resampling contamination (fixed); dead z channels; dead face stream. Geometry otherwise intact |
| H3 missing motion representation | **Supported** | Time reversal changes NLL by 0.003; full frame shuffle by 0.029 |
| H4 poor visual-T5 interface | Scale rejected; weak discrimination supported | Norms matched; pooled clips similar (cos 0.83) |
| H5 length/source shortcuts | **Supported** | Length explains 40-55% of the old shuffle gap; same-video wrong pose recovers about 83% of the remaining NLL benefit |
| H6 decoding bug | Rejected | Greedy matches HF exactly; beam consistent |
| H7 optimisation/budget | Open | 2.6 epochs vs 14-142 in published working systems; not yet tested |
| H8 data noise | Present | 3.2% of train targets are digits/single tokens/"blank"; 5% of val references appear verbatim in train |
| H9 face/non-manual loss | **Supported** for face | Face contributes nothing measurable |

## Gate 1 decision

No data-alignment or wiring failure explains the weak translations. The one confirmed preprocessing
bug is fixed and unit-tested but is too small to be the main cause. The model does use the pose, but
mostly as a source/style signal: what it extracts is largely shared by clips from the same video,
nearly order-invariant, and ignores the face. That points at representation and objective (H1, H3,
H5, H9), so Phase C/D subset experiments are justified, starting from a corrected P0 (fixed
resampling) trained fresh on the pilot cohort.

Recommended screening order (my recommendation, partly departing from the directive):

1. **P0** corrected baseline on the pilot cohort with a budget-scaled warmup.
2. **P3** temporal Conv1D (order-sensitive local modelling): directly targets the measured order
   insensitivity; also used by papers 1, 3 and 6.
3. **P6** contrastive grounding, earlier than the directive places it: it has the only controlled
   evidence in the literature (retrieval from chance to clearly above chance), and our clip vectors
   are weakly discriminative.
4. **Face-local normalisation** (face points relative to a face center/scale): the face stream is
   provably dead under the current normalisation; cheap one-factor test.
5. **P2** velocity: lower priority; paper 1 found no gain and paper 2's gain is single-seed on a small
   random split.
6. **P1** robust clip normalisation: low priority on iSign (shoulder scale already stable).

Every screening run reports D0/D2/D2s/D5 NLL, the length-matched generation test, and the A3 controls.
