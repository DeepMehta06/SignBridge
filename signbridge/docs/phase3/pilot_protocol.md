# Phase 3 pilot protocol (Gate 2)

Prepared 2026-12-16. Supersedes the experiment ordering of the original directive per the owner's
amendments. Artifacts live under `signbridge/runs/phase3/pilot_data/` (git-ignored) and
`C:/Users/Deep/signbridge_local/` (cache, checkpoints, text embeddings; outside OneDrive).

## Source grouping correction

- iSign uids are the only source metadata. Three families exist: `<12-hex>-<n>` and
  `<YouTube id>--<n>` (segments of one video) and `<YouTube id>_<w|d|e1..e4>` (one dictionary
  entry: the word, its definition and example sentences, recorded in one video).
- The grouping used for the existing split (`manifest_builder._uid_group`) missed the dictionary
  family, so each such clip was its own group. Evidence that the family is one source: for every id
  inspected the `_w` text is a word, `_d` its definition and `_e*` sentences using it (e.g.
  `vJ6-7yqLuL4`: "refrain" / "to avoid doing..." / "Please refrain from smoking"), and the word
  clip was in val while its definition and example were in train.
- Corrected rule: `backend/phase3/data/source_groups.py` (tested). 219 corrected groups span
  splits (1,078 clips). Existing manifests are unchanged (the original split stays reproducible);
  130 val and 133 test clips whose group also occurs in train are quarantined
  (`quarantine_val.csv`, `quarantine_test.csv`). 20 of the historical 1,000-clip cohort are among them.

## Cohorts

| File | Rows | Sources | Use |
|---|---:|---:|---|
| `train_tiny128.csv` | 128 | 122 | correctness, memorisation |
| `train_screen5k.csv` | 5,000 | 2,297 | E0-E3 screening |
| `train_confirm20k.csv` | 20,000 | 3,562 | confirmation (Gate 4) |
| `dev1000.csv` | 1,000 | 181 | model selection; source-disjoint from all train |
| `dev_full.csv` | 5,546 | 187 | all eligible val clips |
| `runs/phase3/phase3_dev_prep/val_subset_manifest.csv` | 1,000 | 202 | historical comparisons only |

- Nested: tiny ⊂ screen ⊂ confirm ⊂ train (asserted). Seed 42. Stratified by train-fitted
  `src_length` deciles x target-token terciles x hand validity (>= 0.8 of frames); proportional
  allocation; the dev cohort omits the hand factor. Hashes and coverage statistics:
  `pilot_data/provenance.json`.
- Distribution check (5/25/50/75/95% quantiles): src_length train 33/56/84/121/195, screen
  32/56/84/122/197, confirm 33/56/84/121/194; target tokens identical in all three (5/11/16/21/29);
  degenerate-target share 3.2% / 3.1% / 3.2%. Dev-cohort word types seen in training text: full
  train 93.5%, confirm 86.0%, screen 70.8%.
- Degenerate targets (digits, single tokens, "blank") are kept at natural prevalence in training
  and never removed from evaluation; they are flagged (`degenerate_target`) for separate analysis.
- The test split is untouched and has not been evaluated.

## Cache

`build_pose_cache.py` writes `<uid>.npz` (float32, exact `PosePreprocessor` outputs) under a
directory keyed by a hash of `preprocessor.py` + `constants.py`. The post-fix cache is
`pose_v1_d370157155c6`; the pre-fix cache `pose_v1_0d4f3db3e1ae` is kept only for the historical
step-9,250 diagnostics. Processed length equals manifest `src_length` for every cached clip.
About 260 KB per clip on disk.

## Training protocol (all E-runs)

- Fresh `google-t5/t5-small`, pose side seeded identically (pose stack and adapter are created
  before optional modules, verified by test), seed 42, length-bucketed sampler seeded 42.
- Batch 8 x accumulation 4; AdamW (0.9, 0.98), eps 1e-8, wd 0.01; clip 1.0; bf16 autocast;
  gradient checkpointing; label smoothing 0.1 for the training loss; pose LR 1e-3, T5 LR 1e-4;
  linear warmup over 6% of the step budget then inverse-sqrt (same family as the full run, warmup
  scaled to the budget instead of a fixed 2,000 steps).
- Fixed optimizer-step budget; the checkpoint compared is the final step (predeclared).
- Logged: smoothed training CE, alignment loss, gradient norm at the encoder output from each loss,
  LR, peak VRAM, processed samples/frames/target tokens, wall time; dev curve every `eval_every`
  steps with unsmoothed dev NLL and the length-matched, same-source and time-reversal deltas.

## Screening evaluation (`scripts/phase3_pilot/evaluate_pilot.py`)

NLL panel D0-D9 with source-clustered CIs; beam-4 and greedy generation with BLEU-1/4, chrF,
ROUGE-L, diversity, repeated-3-gram rate, length ratio, EOS and cap rates; length-matched
re-pairing test; input-independent controls fitted on the training cohort; retrieval on a fixed
300-clip pool (30 sources x 10 clips) by likelihood PMI (model-agnostic) and by shared-T5
embedding, over the whole pool and over same-source, length-controlled candidates.

## Contrastive design notes

- Physical batch 8 gives 7 in-batch negatives; accumulation does not add negatives.
- `frozen_text`: pose states are projected into frozen all-MiniLM-L6-v2 sentence space (Apache-2.0,
  revision 1110a243) and scored against every training target of the cohort (5,000 or 20,000
  candidates), not just the batch. Candidates with MiniLM cosine > 0.9 to the anchor's reference,
  or identical normalised text, are excluded as negatives (1.3% of screen clips have such a
  neighbour; pairs in 0.85-0.9 are e.g. "Page 43"/"Page 45" and stay negatives).
- `shared_t5`: the paper's design (same T5 encoder for pose and text, mean pooling, one-directional
  pose->text InfoNCE, tau 0.07, lambda 0.5) with in-batch negatives only; identical texts in a
  batch are excluded as negatives.
