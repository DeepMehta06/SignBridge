# Phase 3 Gate 2 report: pilot data, cache, infrastructure, corrected baseline

Date 2026-12-16. Measured values unless stated. Protocol details: `pilot_protocol.md`.

## Interpretation notes carried forward from Gate 1 (owner amendments)

- The "83%" figure is the fraction of the length-controlled NLL gap recovered by same-source
  re-pairing on the 620-clip subset; it does not measure how much of the network encodes signer identity.
- Near-invariance to time reversal shows weak temporal sensitivity, not a literal bag-of-frames model.
- The face stream is non-discriminative in the step-9,250 checkpoint; the cause and whether face-local
  normalisation fixes it are untested.
- Adapter magnitude mismatch is not supported; semantic/representational mismatch remains possible.
- Optimisation budget remains an open hypothesis.

## Data and protocol

- Source grouping corrected for the dictionary uid family; 219 groups straddled splits. Existing
  manifests unchanged; 130 val / 133 test clips quarantined. Test untouched.
- Nested cohorts tiny128 ⊂ screen5k ⊂ confirm20k, stratified and seeded; dev1000 drawn from 5,546
  val clips whose source never occurs in train (181 sources). Hashes in `provenance.json`.
- Cache (post-resampling-fix) `pose_v1_d370157155c6`: 25,546 clips (plus the tiny cohort, which is
  inside confirm), 6.5 GB on the local SSD, 100% length agreement with manifests. Cold build from the
  USB HDD ran at about 4.5 clips/s (6 workers); cached loading removes the HDD from training.

## Resource measurements (RTX 4060 Laptop 8 GB)

Synthetic worst case (500 frames, 64-token targets, bf16, gradient checkpointing, forward + backward):

| Variant | Params | Pose-side params | Peak alloc B=8 | Peak alloc B=32 | s / micro-batch B=32 |
|---|---:|---:|---:|---:|---:|
| E0 | 60.95M | 0.44M | 0.97 GB | 2.31 GB | 0.69 |
| E1 (+2 conv blocks) | 62.42M | 1.92M | 1.04 GB | 2.43 GB | 0.70 |
| E2 shared-T5 | 60.95M | 0.44M | 1.01 GB | 2.35 GB | 0.73 |
| E2b frozen text | 61.14M | 0.64M | 1.01 GB | 2.31 GB | 0.69 |
| E3 | 62.42M | 1.92M | 1.05 GB | 2.47 GB | 0.74 |

- The handoff's ~7.2 GB for training is not reproduced by the training step itself; at B=8 the
  model needs about 1 GB. The difference was not investigated further (allocator caching under
  varied shapes and the dataloader/eval in the same process are candidates).
- **Protocol change**: pilots use physical batch 32 without accumulation (same effective batch 32).
  This gives 31 in-batch contrastive negatives instead of 7, at equal throughput per sample. Applied
  identically to E0-E3. The original full run used 8 x 4.
- Real 5K training: 0.22 s per optimizer step; 4,000 steps (25.6 epochs) about 15 min plus dev
  evaluations; peak allocated 3.06 GB. Full screening evaluation: about 6 min per checkpoint.

## Sanity checks

- 138 + 6 offline tests pass (temporal padding invariance, other-sample invariance, length-1 clips,
  order sensitivity, receptive field, InfoNCE duplicates and B=1 guard, identical pose-side init
  across variants, baseline state-dict compatibility, retrieval metrics, PMI, partner sampling).
- 128-clip memorisation (no label smoothing, 1,200 steps): unsmoothed NLL on the memorised clips
  E0 0.29, E1 0.17. Both memorise. Wrong-clip penalty on memorised clips only about 1.1-1.4 nats while
  NLL is 0.2-0.3, i.e. teacher-forced recall of memorised sentences leans on the text prefix.
  E1's time-reversal sensitivity on memorised clips is 0.12 nats vs 0.02 for E0.

## Corrected baseline E0 (screen5k, seed 42, 4,000 steps)

Dev curve (unsmoothed NLL, nats/token, dev1000): 10.01 (step 0) -> 4.15 (250) -> 4.05 (1,500) -> 4.01 (2,500)
-> 3.995 (4,000). Length-matched wrong-clip delta 0.017 (250) -> 0.037 (1,500) -> 0.052 (2,500) ->
0.061 (4,000); same-source delta about 0 until step 1,250, then 0.012 at 4,000. Smoothed train CE
5.30 (450) -> 4.87 (3,950). Still improving slowly at the end; not converged.

Reference: the step-9,250 full-data checkpoint (112K clips, pre-fix preprocessing) on the same dev1000:
NLL 3.857, length-matched delta 0.065, same-source 0.014, time reversal 0.0015, PMI retrieval MRR
0.110 (chance 0.034), same-source length-controlled MRR 0.616 (chance 0.537), beam chrF 13.76 vs
13.68 for random length-decile training sentences.

Full E0 screening evaluation: see `gate3_report.md`.

## Phase 2 and PoseStitch notes (not implemented)

- PoseStitch-SLT read via arXiv 2511.00270 (see literature review): CISLR lexicon, English word order.
- CISLR videos (7,050) are on disk under `Datasets/CISLR`; no CISLR video id equals an iSign source
  group in any split. The Phase 2 classifier (`best_isl.pt`, 265 classes) uses 126 hand coordinates
  plus 4 x-only shoulder/wrist values and a temporal CNN; its input schema differs from Phase 3, so
  reuse would require re-extracting CISLR with the Phase 3 preprocessor.
