# Phase 3 Gate 4 report: E0, E2 and E3 on the 20K cohort

Status: E0, E2 (2026-12-16/17 overnight) and E3 (2026-12-17 daytime) complete, seed 42. E1 not run. No full-dataset
training. Sections 1-8 cover E0 vs E2 as first reported; section 10 adds E3.

## 1. Protocol

| Item | Value |
|---|---|
| Train cohort | `train_confirm20k.csv`, 20,000 clips (nested superset of the 5K screen cohort) |
| Dev set | `dev1000.csv`, 1,000 clips from 181 source videos (same as Gate 3) |
| Budget | 16,000 optimizer steps, batch 32 = 512,000 samples = 25.6 epochs |
| Schedule | warmup 6% (960 steps), inverse-sqrt decay; pose LR 1e-3, T5 LR 1e-4; bf16; clip 1.0; label smoothing 0.1 |
| Arms | E0 = baseline (CE only); E2 = CE + 0.5 x shared-T5 InfoNCE (tau 0.07) |
| Snapshots | model-only at 4K, 8K, 12K, 16K; each fully evaluated (NLL panel, retrieval, generation, controls) |
| Seed | 42 only at 20K. 5K references use seeds 42/43/44 |
| Throttle | 0.3 s sleep per step, 4 CPU threads, 1 loader worker, 10 min / 4 min cooldowns between jobs |

**Equal-step vs equal-epoch.** 20K @ 4K steps vs 5K @ 4K steps is the equal-step comparison (same updates, 4x more distinct
data). 20K @ 16K steps vs 5K @ 4K steps is the equal-epoch comparison (both ~25.5 epochs). Caveat: the 20K snapshots at
4K/8K/12K come from a 16K-step schedule, so their learning rate at those steps is higher than in a run that ends there
(at step 4,000 the decay factor is 0.49 vs 0.245 for the 4K-budget run). The intermediate points are trajectory points,
not stand-alone short runs.

**Source disjointness** (`scripts/phase3_pilot/verify_disjointness.py`, `runs/phase3/pilot_data/disjointness.json`):
0 shared uids, 0 shared source groups and 0 shared video stems between every train cohort (full, 20K, 5K) and both dev
sets, between dev and test (quarantine applied), and between train and test (quarantine applied); 0 identical pose arrays
between the 20K cohort and the full dev split. Including the quarantine, train and test share 122 source groups, so the
quarantine must be applied to every test score. 17 normalised reference texts recur between the 20K cohort and dev1000
(informational: common phrases, not leakage of clips).

## 2. Learning curves

![Gate 4 learning curves](figures/gate4_learning_curves.png)

NLL panels use the in-run dev checks every 500 steps; generation panels use the full evaluation of each snapshot.
Hollow markers are the 5K-cohort runs at their final 4K step (E0/E2: seeds 42/43/44; E3: seed 42). E3 is described in
section 10.

## 3. Measured results

### 3.1 Likelihood and grounding (dev1000, micro NLL; deltas = perturbed minus matched, 95% source-clustered CI)

| Checkpoint | Matched NLL | Wrong clip, length-matched | Wrong clip, same source (n=631) | Time-reversed | Time-permuted |
|---|---|---|---|---|---|
| E0 20K @ 4K | 3.963 | 0.051 [0.026, 0.076] | 0.025 [0.011, 0.043] | -0.001 | -0.021 |
| E0 20K @ 8K | 3.900 | 0.084 [0.055, 0.120] | 0.025 [0.017, 0.034] | 0.004 | 0.024 |
| E0 20K @ 12K | 3.878 | 0.102 [0.071, 0.144] | 0.033 [0.023, 0.045] | 0.006 | 0.029 |
| E0 20K @ 16K | 3.863 | 0.113 [0.081, 0.154] | 0.037 [0.027, 0.048] | 0.009 | 0.036 |
| E2 20K @ 4K | 3.916 | 0.109 [0.091, 0.131] | 0.052 [0.040, 0.063] | 0.004 | 0.021 |
| E2 20K @ 8K | 3.863 | 0.153 [0.133, 0.177] | 0.086 [0.072, 0.101] | 0.010 | 0.038 |
| E2 20K @ 12K | 3.837 | 0.184 [0.161, 0.211] | 0.105 [0.088, 0.125] | 0.016 | 0.046 |
| E2 20K @ 16K | 3.826 | 0.205 [0.180, 0.235] | 0.118 [0.100, 0.137] | 0.016 | 0.051 |
| E0 5K @ 4K (3-seed mean) | 3.997 | 0.067 | 0.019 | 0.002 | 0.010 |
| E2 5K @ 4K (3-seed mean) | 3.989 | 0.114 | 0.049 | 0.003 | 0.023 |

Modality removal at 16K (delta NLL, input zeroed with validity off): hands 0.185 (E0) / 0.196 (E2); body 0.081 / 0.132;
face 0.038 / 0.068. Constant-pose input: 0.42 (E0) / 2.14 (E2). The E2 constant-pose value reflects strong sensitivity to
an out-of-distribution input under the contrastive objective; it is not a grounding measure.

### 3.2 Retrieval at 16K (170 queries, 17 sources; R@1)

| Scorer | Pool | Chance | E0 | E2 |
|---|---|---|---|---|
| Likelihood PMI | all 170 | 0.006 | 0.041 | 0.106 |
| Likelihood PMI | same source, length-controlled (~4.4 candidates) | 0.304 | 0.406 | 0.494 |
| Shared-T5 embedding | all 170 | 0.006 | 0.018 | 0.106 |
| Shared-T5 embedding | same source, length-controlled | 0.304 | 0.359 | 0.535 |

E0 has no trained alignment head, so its embedding retrieval is a reference point, not a fair comparison. The query
pool is small (170); these numbers carry wide uncertainty.

### 3.3 Translation (beam 4, dev1000)

| Checkpoint | BLEU-1 | BLEU-4 | chrF | ROUGE-L | Distinct /1000 | Mean words | Length ratio | Rep. trigram | Top output count |
|---|---|---|---|---|---|---|---|---|---|
| E0 20K @ 4K | 13.64 | 0.31 | 12.97 | 0.090 | 206 | 14.3 | 1.28 | 0.249 | 219 |
| E0 20K @ 8K | 12.27 | 0.31 | 13.50 | 0.093 | 211 | 17.5 | 1.57 | 0.452 | 144 |
| E0 20K @ 12K | 11.17 | 0.25 | 13.93 | 0.092 | 255 | 19.2 | 1.72 | 0.539 | 178 |
| E0 20K @ 16K | 12.50 | 0.29 | 13.90 | 0.095 | 308 | 17.5 | 1.56 | 0.428 | 87 |
| E2 20K @ 4K | 13.16 | 0.28 | 12.83 | 0.085 | 472 | 13.5 | 1.21 | 0.222 | 41 |
| E2 20K @ 8K | 12.59 | 0.50 | 13.48 | 0.089 | 605 | 14.3 | 1.28 | 0.236 | 52 |
| E2 20K @ 12K | 13.17 | 0.39 | 13.70 | 0.090 | 654 | 13.4 | 1.20 | 0.206 | 40 |
| E2 20K @ 16K | 13.62 | 0.41 | 13.73 | 0.095 | 720 | 13.3 | 1.19 | 0.222 | 33 |
| E0 5K @ 4K (3-seed mean) | 11.49 | 0.22 | 14.01 | 0.077 | 297 | 14.8 | 1.33 | 0.405 | — |
| E2 5K @ 4K (3-seed mean) | 12.63 | 0.26 | 13.46 | 0.085 | 648 | 13.6 | 1.22 | 0.289 | — |

Input-independent controls (identical for both arms): random train reference chrF 12.67 (BLEU-4 0.08); random train
reference from the same length decile (uses oracle reference length) chrF 13.65 (BLEU-4 0.09); most frequent reference per
length decile chrF 12.10; constant "Let me tell you about it." chrF 6.58.

Generation-level grounding (chrF of matched outputs minus outputs for length-matched wrong clips, source-clustered CI):
E0 @ 16K +0.55 [0.25, 0.83]; E2 @ 16K +1.27 [0.88, 1.67]. E2 rises from +0.53 at 4K to +1.27 at 16K; E0 stays near +0.5.

### 3.4 Equal-step and equal-epoch summary

| Comparison | E0 | E2 |
|---|---|---|
| Equal step (4K): NLL 20K vs 5K | 3.963 vs 3.997 | 3.916 vs 3.989 |
| Equal step (4K): length-matched gap | 0.051 vs 0.067 | 0.109 vs 0.114 |
| Equal epoch (~25.5): NLL 20K@16K vs 5K@4K | 3.863 vs 3.997 | 3.826 vs 3.989 |
| Equal epoch: length-matched gap | 0.113 vs 0.067 | 0.205 vs 0.114 |
| Equal epoch: same-source gap | 0.037 vs 0.019 | 0.118 vs 0.049 |
| Equal epoch: chrF | 13.90 vs 14.01 | 13.73 vs 13.46 |
| Equal epoch: distinct outputs | 308 vs 297 | 720 vs 648 |

At equal steps the larger cohort gives a modestly lower NLL and roughly unchanged grounding. At equal epochs, 4x more
data lowers NLL for both arms and nearly doubles both grounding gaps; E2 keeps its relative advantage (length-matched gap
1.8x E0, same-source gap 3.2x E0). chrF moves little with scale for either arm (one seed at 20K).

## 4. chrF regression investigation

`scripts/phase3_pilot/analyze_chrf.py`, E0 (A) vs E2 (B), same 1,000 clips, source-clustered paired bootstrap.

| Step | chrF A / B | A truncated to B's word counts | delta chrF (B-A) | delta char precision | delta char recall | chrF beta=1 A / B | B better per sentence |
|---|---|---|---|---|---|---|---|
| 4K | 12.97 / 12.83 | 11.53 | -0.14 [-0.47, +0.18] | +0.63 [+0.08, +1.15] | -0.29 [-0.63, +0.04] | 13.35 / 13.46 | 45.5% |
| 8K | 13.50 / 13.48 | 12.04 | -0.03 [-0.34, +0.30] | +1.49 [+0.96, +1.98] | -0.40 [-0.74, -0.04] | 13.26 / 13.79 | 49.4% |
| 12K | 13.93 / 13.70 | 12.10 | -0.22 [-0.55, +0.10] | +2.67 [+2.13, +3.21] | -1.00 [-1.34, -0.66] | 13.24 / 14.12 | 46.3% |
| 16K | 13.90 / 13.73 | 12.12 | -0.17 [-0.55, +0.21] | +1.79 [+1.28, +2.26] | -0.66 [-1.06, -0.25] | 13.53 / 14.09 | 47.8% |
| 5K s42 / s43 / s44 | — | — | -0.58 / -0.73 / -0.32 | +0.31 / +0.28 / +0.28 (CIs include 0) | -0.79 / -0.96 / -0.46 | — | 45% (s42) |

Findings:

1. **At 20K the chrF deficit is smaller and no longer distinguishable from zero** at any snapshot (all CIs include 0),
   whereas it was significant in two of three seeds at 5K. One seed; not yet a replicated result.
2. **The mechanism is the same as at 5K: precision vs recall under beta=2.** E2 has significantly higher character
   precision (+1.8 at 16K) and lower character recall (-0.7). chrF weights recall 2:1, so the longer E0 outputs score
   higher. With beta=1, E2 is ahead at every snapshot.
3. **E0's advantage depends on length.** E0 outputs average 17.5 words against 13.3 for E2 (length ratio vs references
   1.56 vs 1.19). Cut to E2's word counts, E0 falls to 12.12 chrF, below E2's 13.73. Truncation is a rough control
   (cut sentences are unnatural), so this bounds rather than measures the length effect.
4. **E0 outputs are templated.** The top 10 distinct outputs cover 44.5% of E0's predictions vs 13.8% for E2;
   repeated-trigram rate 0.43 vs 0.22. E0's most frequent output ("He said that he is very happy to be a part of the BJP.")
   appears 87 times; E2's most frequent ("Let me tell you about it.") 33 times.
5. **Per sentence the arms are close to even**: E2 better on 47.8%, ties 2.8%.

Conclusion: the chrF regression is mostly a length and recall effect of chrF beta=2 combined with E0's long, repetitive
template outputs. It is not evidence that E2 translates worse. It is also not evidence that E2 translates better:
BLEU-4 (0.41 vs 0.29) and word unigram precision (9.76 vs 9.41) are both near the floor.

## 5. Qualitative comparison (same clips, 16K)

Full sets: `runs/phase3/pilot/chrf_E0_vs_E2_confirm20k_step16000/qualitative_same_clips.csv` (40 fixed random clips, 15
largest gains each way). Representative rows:

| Reference | E0 | E2 |
|---|---|---|
| These images went viral. | He said that he is very happy to be a part of the BJP. | The video went viral on social media. |
| Page 34 | I'm going to tell you. | Page 82. |
| Here are some pictures given below. | Isn't it? | What do you see in the picture? |
| A video of a boy selling Samosa and Dahi Kachori has gone viral on social media. | He said that he is very happy to be a part of the BJP and the BJP. He said ... | Earlier, a video of a man in a samaritan in a samaritan ..., was posted on social media. |
| They banned Apps as they are widely used by Indians and are a threat to the security of the country. | He said that he is very happy to be a part of the BJP. He is very happy ... | This is why he was arrested. He was arrested and charged with aggravated battery. |
| Write the answers in the space provided. | What is the difference between the two? | Page 82. |
| Based on the poem, assign roles to them. | In the middle of the page, you can see a picture of a tree. | a saree. |
| The government always opressess the Deaf. We advocate for their demands ... | Isn't it? | What do you think? |

Pattern: E2 more often lands on the clip's genre or topic (textbook page vs news vs viral video) and produces
clip-specific phrasings; neither model reliably recovers sentence content. Numbers and named entities are wrong
("Page 82" for "Page 34"). Both models produce frequent generic fillers.

## 6. Interpretation

Measured:

- Data scale (5K to 20K at equal epochs) improves matched NLL and roughly doubles both grounding gaps for both arms.
- E2 keeps a consistent advantage over E0 at 20K on matched NLL (-0.037 at 16K), length-matched gap (1.8x),
  same-source gap (3.2x), PMI retrieval, output diversity (720 vs 308 distinct) and repetition (0.22 vs 0.43), at every
  snapshot.
- E2's generated text depends more on the input (generation-level chrF effect +1.27 vs +0.55), so the grounding gain
  reaches the outputs, not only the likelihood.
- Absolute translation quality remains near input-independent baselines for both arms: chrF 13.7-13.9 against 13.65 for
  a random same-length-decile train reference; BLEU-4 below 0.5.

Not established:

- That E2 translates better. Per the directive, the larger grounding gap is not taken as evidence of better translation.
  The translation metrics are mixed and near the floor.
- Temporal modelling: order sensitivity stays small for both arms (time-reversal delta 0.016, permutation 0.051 for E2 at
  16K). Whether this reflects the encoder (no temporal blocks), the data, or the optimisation budget is open.
- Optimisation: E2's NLL and grounding curves are still rising at 16K; E0's grounding curve is flattening. The budget
  hypothesis stays open.
- Dataset scale beyond 20K: the trend is positive, but there is no evidence yet at full scale.
- All 20K results are single-seed.

E2 remained the leading candidate at this point; see section 10 for E3.

## 7. E1 and E3 at 20K

- **E3 (temporal blocks + shared-T5) is justified.** It tests the open temporal hypothesis on the leading candidate. At
  5K, temporal blocks had no measurable effect; the order-sensitivity numbers above show the current model barely uses
  temporal order, so 20K is a reasonable place to retest.
- **E1 (temporal blocks, no alignment) is lower priority.** It tests the temporal hypothesis on the baseline, which is no
  longer the candidate. It isolates the temporal effect from the alignment interaction, which is useful but not needed
  for the next decision.

## 8. Measured cost and second-seed estimate

| Item | Measured |
|---|---|
| E0 training, 16K steps | 7,014 s wall (1.95 h), of which 4,800 s throttle sleep; 2,214 s compute |
| E2 training, 16K steps | 7,457 s wall (2.07 h), of which 4,800 s throttle sleep; 2,657 s compute |
| Snapshot evaluation | 298-332 s each (8 evaluations, 41.6 min total) |
| Full queue incl. cooldowns | 18:31 to 00:10 = 5 h 39 min |
| GPU telemetry (338 samples, 60 s) | mean 64.6 C, p95 78 C, max 86 C; mean 35.8 W, max 125 W; 3.8% of samples at or above 80 C |

The 80 C+ samples fall in unthrottled phases (in-run dev checks and snapshot evaluations); training steps stay in the
60s.

**Second seed of E0 + E2 at 20K**: about 5.7 h with the same throttled protocol and all 8 snapshot evaluations (one
night); about 4.8 h if only the 16K snapshots are evaluated. Unthrottled GPU time would be about 2.1 h. This replaces the
earlier ~4.5 h figure, which double-counted.

**E1 + E3 at 20K**: same structure, estimated 5.8-6.2 h throttled for both (temporal blocks add parameters and a small
per-step cost; E3 also carries the InfoNCE cost measured for E2). E3 alone: about 3 h.

## 9. Artifacts

- Training: `runs/phase3/pilot/{E0,E2}_confirm20k_s42/` (dev curves, train logs), logs `*.log`
- Evaluations: `runs/phase3/pilot/eval_{E0,E2}_confirm20k_s42_step{04000,08000,12000,16000}/`
- chrF decomposition: `runs/phase3/pilot/chrf_E0_vs_E2_confirm20k_step{04000,08000,12000,16000}/`
- Telemetry: `runs/phase3/pilot/gate4_gpu_telemetry.csv`; queue log `gate4_queue.log`; post-queue log `after_gate4.log`
- Checkpoints (local, not in git): `C:/Users/Deep/signbridge_local/runs/pilot/{E0,E2}_confirm20k_s42/`
- Aborted first launch (0.15 s throttle, stopped for temperature): `runs/phase3/pilot/aborted/`
- Figure: `docs/phase3/figures/gate4_learning_curves.png`

## 10. E3 (temporal blocks + shared-T5) on the 20K cohort

Config `scripts/phase3_pilot/configs/E3_20k.json`: identical to `E2_20k.json` except `temporal_blocks: 2` (mask-aware
residual Conv1D, k=5; +1,476,864 parameters). Same cohort, budget, seed, schedule, throttle and evaluation.

### 10.1 Measured results (dev1000)

| Checkpoint | Matched NLL | Length-matched gap | Same-source gap | Time-reversed | Time-permuted | chrF | BLEU-4 | Distinct | Rep. trigram | PMI R@1 (all) |
|---|---|---|---|---|---|---|---|---|---|---|
| E3 20K @ 4K | 3.917 | 0.114 [0.092, 0.139] | 0.049 [0.037, 0.062] | 0.004 | 0.038 | 13.01 | 0.33 | 465 | 0.193 | 0.047 |
| E3 20K @ 8K | 3.842 | 0.182 [0.158, 0.210] | 0.087 [0.074, 0.101] | 0.013 | 0.087 | 13.43 | 0.57 | 618 | 0.252 | 0.071 |
| E3 20K @ 12K | 3.805 | 0.237 [0.211, 0.268] | 0.124 [0.105, 0.145] | 0.025 | 0.109 | 14.06 | 0.50 | 749 | 0.268 | 0.118 |
| E3 20K @ 16K | 3.787 | 0.258 [0.231, 0.290] | 0.143 [0.121, 0.167] | 0.033 | 0.131 | 14.31 | 0.72 | 802 | 0.263 | 0.176 |
| E2 20K @ 16K | 3.826 | 0.205 [0.180, 0.235] | 0.118 [0.100, 0.137] | 0.016 | 0.051 | 13.73 | 0.41 | 720 | 0.222 | 0.106 |
| E0 20K @ 16K | 3.863 | 0.113 [0.081, 0.154] | 0.037 [0.027, 0.048] | 0.009 | 0.036 | 13.90 | 0.29 | 308 | 0.428 | 0.041 |
| E3 5K @ 4K (Gate 3, s42) | — | — | — | — | — | 13.53 | — | 590 | 0.285 | — |

Further E3 @ 16K values: BLEU-1 13.83, ROUGE-L 0.101, mean words 13.8 (length ratio 1.23), most frequent output 18 of
1,000, PMI R@1 same-source length-controlled 0.565 (chance 0.304), embedding R@1 all-pool 0.188, generation-level chrF
effect vs length-matched wrong clips +1.53 [1.17, 1.91] (E2 +1.27, E0 +0.55). Time-order deltas with CIs at 16K:
permuted 0.131 [0.116, 0.147] vs E2 0.051 [0.038, 0.062]; reversed 0.033 [0.026, 0.040] vs E2 0.016 [0.010, 0.022].
Modality removal at 16K: hands 0.185, body 0.296, face 0.211 (E2: 0.196, 0.132, 0.068).

### 10.2 chrF comparisons (source-clustered paired bootstrap)

| Pair | Step | chrF A / B | delta chrF (B-A) | delta char precision | delta char recall | B better per sentence |
|---|---|---|---|---|---|---|
| E2 vs E3 | 4K | 12.83 / 13.01 | +0.19 [-0.13, +0.50] | -0.08 [-0.60, +0.43] | +0.24 [-0.10, +0.57] | 47.5% |
| E2 vs E3 | 8K | 13.48 / 13.43 | -0.04 [-0.38, +0.28] | +0.41 [-0.14, +0.96] | -0.13 [-0.47, +0.20] | 47.2% |
| E2 vs E3 | 12K | 13.70 / 14.06 | +0.36 [+0.02, +0.70] | -0.24 [-0.80, +0.33] | +0.49 [+0.12, +0.86] | 50.4% |
| E2 vs E3 | 16K | 13.73 / 14.31 | +0.59 [+0.21, +0.98] | +0.25 [-0.33, +0.87] | +0.66 [+0.25, +1.08] | 50.9% |
| E0 vs E3 | 16K | 13.90 / 14.31 | +0.42 [+0.02, +0.84] | +2.04 [+1.50, +2.57] | +0.01 [-0.42, +0.42] | 50.6% |

E3 at 16K exceeds E0 on chrF with a CI excluding zero, and does so without the
length effect: its character recall equals E0's while its outputs are 21% shorter (13.8 vs 17.5 words) and its
precision is higher. The margin is small (+0.42, lower bound +0.02) and single-seed.

### 10.3 Same clips (16K; `runs/phase3/pilot/chrf_E2_vs_E3_confirm20k_step16000/qualitative_same_clips.csv`)

| Reference | E2 | E3 |
|---|---|---|
| People were extremely angry and said #Shame on the makers | This is why he decided to make a decision. | The video went viral on social media. |
| There are 12 months in a year. | Page number 82. | How many squares do you have? |
| They banned Apps as they are widely used by Indians and are a threat to the security of the country. | This is why he was arrested. He was arrested and charged with aggravated battery. | There are a lot of people in India who are suffering from COVID-19 and are suffering from COVID-19. |
| So, why did you ask for $5000 loan? | I'll tell you what you're doing and then you'll have to wait for the next day. | I'll tell you about it. I'll tell you about it. |
| Do they get pension? No. They don't get many such benefits. | This is the first time that India has been able to win the World Cup. | This is why he decided to take a step back. |

Content recovery is still absent for both. E3's outputs remain generic or topic-level; the metric gain is not visible as
correct sentence content in these examples.

### 10.4 Interpretation

Measured:

- At 20K, adding the temporal blocks to E2 improves every tracked measure at 16K: matched NLL (-0.039 vs E2), both
  grounding gaps, retrieval, diversity, BLEU-4, chrF (+0.59 [0.21, 0.98] vs E2) and generation-level grounding.
- Order sensitivity rises clearly: the time-permutation delta is 2.6x E2's and the time-reversal delta 2.1x, with
  non-overlapping CIs. The temporal blocks make the model use frame order, which they did not measurably do at 5K
  (Gate 3: no effect alone or combined). Data scale is the most likely reason the effect appears now; this is a
  hypothesis, since the 5K and 20K runs differ in data and step count together.
- E3 relies far more on body and face channels than E2 (body 0.296 vs 0.132, face 0.211 vs 0.068), with similar
  reliance on hands.
- E3's curves are still improving at 16K (NLL and gaps); the optimisation budget hypothesis stays open.

Not established:

- Better translation in a practical sense. chrF 14.31 is +0.66 above the oracle-length random-reference control (13.65)
  and BLEU-4 is 0.72; outputs do not yet carry sentence content.
- Robustness to seed: every 20K result is seed 42. The E2-vs-E3 and E0-vs-E3 chrF margins are small enough that a second
  seed is needed before final selection.
- Whether the temporal effect needs the alignment loss. E1 (temporal blocks alone at 20K) is the run that isolates it.

**E3 is the new leading candidate** at 20K, provisionally (one seed).

### 10.5 Cost

| Item | Measured |
|---|---|
| E3 training, 16K steps | 7,978 s wall (2.22 h), of which 4,800 s throttle; 3,178 s compute (1.20x E2's compute) |
| Snapshot evaluation | 276-336 s each |
| Run window | 12:42 to 15:40 (2 h 58 min) including cooldowns |
| GPU telemetry (180 samples) | mean 64.3 C, p95 86 C, max 87 C; 7.8% of samples at or above 80 C (daytime ambient; peaks during evaluation). One power sample (590 W) is a sensor glitch and is excluded from interpretation |

### 10.6 Options for the next step (each one overnight or less, one GPU job at a time)

| Option | What it settles | Throttled time |
|---|---|---|
| Second seed of E3 and E2 at 20K | whether E3 > E2 survives a seed change | ~6.0 h (8 snapshot evals); ~5.0 h with 16K evals only |
| E1 at 20K | whether the temporal gain needs the alignment loss | ~3.0 h |
| Second seed of E3 only, plus E1 | seed check of the leader and the isolation test | ~6.0 h |
