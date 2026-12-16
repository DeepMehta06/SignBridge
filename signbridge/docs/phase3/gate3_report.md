# Phase 3 Gate 3 report: E0-E3 screening on the 5K cohort

Date 2026-12-16. All runs: screen5k (5,000 clips), seed 42 unless stated, 4,000 optimizer steps at
batch 32 (25.6 epochs), warmup 240 steps then inverse-sqrt, pose LR 1e-3 / T5 LR 1e-4, label
smoothing 0.1, final checkpoint evaluated on dev1000 (1,000 clips, 181 sources, source-disjoint from
train). Alignment runs: lambda 0.5, tau 0.07. Comparison table: `runs/phase3/pilot/gate3_comparison.csv`.

Scales: NLL in nats/token (unsmoothed); deltas = NLL(intervention) - NLL(matched), positive means the
true clip helps; CIs are 95% cluster bootstraps over sources. BLEU/chrF are sacreBLEU 0-100;
ROUGE-L 0-1. Retrieval pool: 300 clips (30 sources x 10); chance MRR 0.034 over the pool, 0.537 within
same-source length-controlled candidates.

## Results (seed 42)

| | 9,250 ckpt (112K) | E0 | E1 temporal | E2 shared-T5 | E2b frozen text | E3 temporal + shared-T5 |
|---|---:|---:|---:|---:|---:|---:|
| Dev NLL | 3.857 | 3.995 | 4.001 | 3.991 | 4.007 | 3.983 |
| Delta length-matched wrong clip (mean of 3 seeds) | 0.065 | 0.061 | 0.057 | **0.113** | 0.072 | **0.113** |
| CI (shuffle seed 0) | [0.043, 0.088] | [0.041, 0.087] | [0.039, 0.076] | [0.094, 0.134] | [0.050, 0.095] | [0.094, 0.141] |
| Delta same-source wrong clip | 0.014 | 0.012 | 0.013 | **0.057** | 0.026 | 0.040 |
| CI | [0.010, 0.020] | [0.006, 0.018] | [0.008, 0.019] | [0.044, 0.071] | [0.013, 0.039] | [0.029, 0.052] |
| Delta frame shuffle | 0.029 | 0.013 | 0.008 | 0.025 | 0.015 | 0.036 |
| Delta time reversal | 0.002 | 0.002 | 0.003 | 0.001 | 0.001 | 0.004 |
| Delta hands embedding dropped | 0.018 | 0.005 | 0.007 | 0.042 | 0.005 | 0.026 |
| Delta face embedding dropped | -0.001 | 0.003 | 0.001 | 0.007 | 0.004 | 0.005 |
| Delta constant representation | 1.11 | 0.15 | 0.11 | 2.60 | 0.11 | 1.91 |
| PMI retrieval MRR (pool) | 0.110 | 0.064 | 0.069 | 0.105 | 0.088 | 0.101 |
| PMI MRR same-source length-controlled | 0.616 | 0.599 | 0.574 | 0.624 | 0.606 | 0.618 |
| Shared-T5 embedding R@10 / MRR | 0.118 / 0.055 | 0.106 / 0.057 | 0.082 / 0.054 | 0.329 / 0.153 | 0.135 / 0.062 | 0.312 / 0.148 |
| Beam BLEU-1 / BLEU-4 | 11.68 / 0.23 | 11.24 / 0.22 | 10.13 / 0.22 | 12.45 / 0.35 | 11.63 / 0.32 | 11.90 / 0.19 |
| Beam chrF / ROUGE-L | 13.76 / 0.078 | 13.80 / 0.073 | 13.80 / 0.073 | 13.21 / 0.087 | 13.87 / 0.073 | 13.53 / 0.082 |
| Distinct beam outputs / 1000 | 199 | 224 | 176 | 652 | 522 | 590 |
| Beam repeated-trigram rate | 0.41 | 0.51 | 0.60 | 0.29 | 0.42 | 0.29 |
| Greedy cap-hit rate | 0.45 | 0.01 | 0.03 | 0.05 | 0.04 | 0.03 |
| Generated/reference word ratio | 1.37 | 1.33 | 1.47 | 1.24 | 1.25 | 1.28 |
| Generation length-matched effect BLEU-1 | 0.44 | 0.33 | 0.37 | **1.34** | 0.45 | 0.74 |
| Generation length-matched effect chrF [CI] | 0.27 [-0.06, 0.56] | 0.41 [0.14, 0.67] | 0.46 [0.25, 0.69] | 0.70 [0.39, 1.03] | 0.48 [0.18, 0.75] | 0.61 [0.33, 0.93] |

Input-independent control on the same cohort (random training sentence from the clip's length decile,
10 seeds): BLEU-1 10.57, chrF 13.68.

## Findings (seed 42 unless stated; see the seed table below)

1. **Shared-encoder contrastive grounding (E2) is the only intervention with a clear grounding gain.**
   Against E0: length-matched delta 0.113 vs 0.061 and same-source delta 0.057 vs 0.012 (non-overlapping
   CIs); objective-agnostic PMI retrieval MRR 0.105 vs 0.064; the length-matched generation effect on
   BLEU-1 is 4x larger; hand dependence rises 9x. Dev NLL is unchanged (3.991 vs 3.995), so the gain
   does not come from a better fit to the references overall.
2. **Translation is mixed.** E2 improves BLEU-1 (+1.2), BLEU-4 (+0.13), ROUGE-L (+0.014), distinct
   outputs (652 vs 224) and repetition (0.29 vs 0.51), but chrF falls 0.59 (paired cluster CI
   [-0.93, -0.24]). Decomposition: character n-gram precision rises slightly (0.141 vs 0.138) and recall
   falls (0.130 vs 0.138); E2 outputs are shorter (13.9 vs 14.8 words) and less generic. chrF weights
   recall twice as heavily as precision and rewards frequent generic n-grams. This is a measured regression,
   not dismissed. Absolute quality is still far from usable translation; E0 and E2 are both close to
   the input-independent control on chrF.
3. **Temporal Conv1D (E1) shows no measurable effect at 5K.** Grounding, translation and order
   sensitivity are unchanged (time reversal 0.003). On 128 memorised clips the same blocks did make
   the model order-sensitive (0.12 vs 0.02), so the blocks can carry order information; at 5K the model
   does not learn to use it. Inconclusive, not rejected (5K is below ISLiM's reported CE-collapse
   regime; Gate 4 should retest at 20K).
4. **No positive interaction.** E3 matches E2 on the length-matched delta but has a smaller same-source
   delta (0.040 vs 0.057) and lower BLEU-4. E3 also showed an early transient: dev NLL 6.8 at step 250
   and 6.3 at step 500 while training CE was normal, recovering to 4.06 by step 1,000. Cause not diagnosed.
5. **Frozen text space (E2b) is much weaker than the shared T5 encoder** despite 5,000 negatives versus
   31: same-source delta 0.026 vs 0.057. Negative count was not the binding constraint; aligning the
   states the decoder actually attends to (shared encoder) matters more.
6. **E2's large constant-representation delta (2.60) is not grounding evidence by itself.** It shows
   stronger dependence on realistic-looking input, which can be fragility. It is reported alongside the
   wrong-clip and retrieval measures, which do support content-specific use.
7. **Data scale.** E0 on 5K matches the 112K step-9,250 checkpoint on every grounding measure,
   suggesting data quantity was not what limited grounding under CE-only training. One seed each;
   different preprocessing (pre/post resampling fix).

## Seed replication: E0 vs E2, seeds 42 / 43 / 44

Same data, budget and evaluation; only the training seed (init of the pose side, data order) differs.

| Measure | E0 mean (sd) | E2 mean (sd) | E2 - E0 per seed |
|---|---:|---:|---|
| Dev NLL | 3.997 (0.011) | 3.990 (0.007) | -0.004, -0.006, -0.013 |
| Delta length-matched wrong clip | 0.068 (0.020) | 0.113 (0.012) | +0.052, +0.035, +0.048 |
| Delta same-source wrong clip | 0.019 (0.013) | 0.049 (0.012) | +0.045, +0.022, +0.025 |
| Delta time reversal | 0.002 (0.002) | 0.003 (0.002) | -0.001, +0.002, +0.001 |
| PMI retrieval MRR (pool) | 0.070 (0.016) | 0.105 (0.003) | +0.041, +0.013, +0.050 |
| PMI MRR same-source length-controlled | 0.581 (0.026) | 0.618 (0.006) | +0.025, +0.026, +0.061 |
| Shared-T5 embedding MRR (trained on by E2) | 0.055 (0.002) | 0.151 (0.002) | +0.096, +0.095, +0.097 |
| BLEU-1 | 11.49 (0.50) | 12.63 (0.45) | +1.22, +1.98, +0.23 |
| BLEU-4 | 0.22 (0.03) | 0.26 (0.08) | +0.13, -0.01, +0.00 |
| chrF | 14.01 (0.36) | 13.46 (0.25) | -0.59, -0.73, -0.33 |
| ROUGE-L | 0.077 (0.004) | 0.085 (0.005) | +0.014, +0.013, -0.003 |
| Distinct outputs / 1000 | 297 (88) | 648 (32) | +428, +284, +342 |
| Beam repeated-trigram rate | 0.41 (0.09) | 0.29 (0.04) | -0.22, -0.13, +0.00 |
| Generated/reference word ratio | 1.33 (0.06) | 1.22 (0.03) | -0.09, -0.19, -0.04 |
| Generation length-matched effect BLEU-1 | 0.51 (0.17) | 1.04 (0.35) | +1.01, +0.60, -0.01 |

Seed variation in E0 is large (same-source delta 0.012-0.034; chrF 13.80-14.43): single-seed E0
comparisons understate uncertainty. E2 beats E0 on every grounding measure in 3/3 seeds and is
more seed-stable; chrF is lower in 3/3 seeds; BLEU-4 does not discriminate. With three seeds a
per-metric sign test cannot go below p = 0.125, so this is consistent evidence, not a formal result.

## E4: source-aware hard negatives (E2 + same-source texts), seed 42

For each anchor, up to 4 references of other clips from the same source video with similar length
(|dL| <= max(3, 15%)) are added as extra InfoNCE candidates, drawn from the whole training split (text
only), excluding identical references and those with frozen MiniLM cosine > 0.8 to the anchor's
reference (`build_hard_negatives.py`; 94% of anchors have candidates, 8.0 on average, median cosine
0.17). Only the alignment candidate set changes.

| | E2 (seed 42) | E4 |
|---|---:|---:|
| Dev NLL | 3.991 | 3.998 |
| Delta length-matched | 0.113 [0.094, 0.134] | 0.102 [0.082, 0.127] |
| Delta same-source | 0.057 [0.044, 0.071] | 0.039 [0.029, 0.050] |
| PMI MRR pool / R@1 | 0.105 / 0.024 | 0.114 / 0.047 |
| PMI MRR same-source length-controlled | 0.624 | 0.626 |
| BLEU-1 / chrF / ROUGE-L | 12.45 / 13.21 / 0.087 | 12.94 / 12.99 / 0.085 |
| Distinct outputs | 652 | 609 |

No demonstrated benefit: the same-source NLL gap is lower (within about 1.5 sd of E2's seed spread),
same-source retrieval is unchanged, pool retrieval slightly higher. Not adopted. Possible reasons, untested: the hard
negatives come mostly from clips whose poses the model never trains on, and same-source sentences in
news segments may share topic words that the 0.8 cosine filter does not treat as equivalent.

## Decision (Gate 3)

1. **Retain shared-T5 contrastive grounding (E2 configuration) as the leading candidate.** It is the
   only intervention that improves all length- and source-controlled grounding measures, consistently
   over three seeds, without hurting dev NLL. Caveat: chrF is lower in every seed, and absolute
   translation quality remains near input-independent controls.
2. **Temporal Conv1D: inconclusive at 5K**, no measurable effect alone or combined. Retest at 20K
   rather than stacking it by default.
3. **Frozen-text alignment and same-source hard negatives: not adopted** on current evidence.
4. **Gate 4 proposal**: E0 vs E2 on the 20K cohort with the epoch count held (16,000 steps), plus E1
   and E3 to retest the temporal blocks where data scale may matter. Measured cost basis: 0.22 s/step,
   about 60 min training + 6 min evaluation per run.
