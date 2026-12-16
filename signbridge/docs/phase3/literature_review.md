# Phase 3 literature review (pose-to-English ISL translation)

Prepared 2026-12-16. Every number below was read from the paper text (PDFs downloaded and text-extracted
locally) unless marked otherwise. "Not found" means the detail was absent from what could be read.
ACL Anthology HTML pages refused connections during this session; PDFs were obtained directly.

## Protocol warning before any comparison

Published iSign numbers use different splits, text normalization and BLEU implementations. They are
not comparable with each other or with our runs:

| Work | Split used | Text processing | BLEU implementation |
|---|---|---|---|
| iSign (2024) | 80/10/10, method not described beyond percentages | not described | not described |
| ISLiM (2026) | own 90/5/5 **random per-clip** split, seed 42 | PoseStitch pipeline: lowercase, strip punctuation, split digits, anonymize names, words seen <3 times -> `<UNK>` | sacreBLEU 13a and PoseStitch add-1 smoothed |
| Motion features (2026) | 10% held-out of an 18,867-clip subset (part AD only) | not described | not stated |
| Grounding (2026) | 1,940-clip dev split **held out by source video** | 3,408 degenerate targets removed | unsmoothed NLTK BLEU (0-1 scale), chrF via sacreBLEU |
| **Ours** | **source-group split** (code: `manifest_builder.py`, groups from uid prefix, seed 42); val shares 0.4% of videos with train (uids without a numeric suffix) | raw text, cased | sacreBLEU 13a, 0-100 |

A random per-clip split puts adjacent segments of the same recording in train and test. Our split is
grouped by source, so it is closer to the grounding paper's held-out-video dev split than to ISLiM's.

## 1. Shrestha & Zhang, Shared-Encoder Contrastive Grounding (WSLP 2026, pp. 132-140)

- **Data**: iSign raw 124,194 pairs / 3,726 videos; WSLP val 5,256 and test 5,333 clips from disjoint
  videos (0 overlap, Table 1). Dev = 1,940 clips held out by video. 3,408 targets that are a single
  token, bare digits or punctuation removed (most frequent raw target is "2").
- **Inputs**: 103 MediaPipe landmarks (both hands, upper body, 40 face points), 2D only, 25 fps.
- **Normalization (Sec. 3.1)**: per-frame shoulder-midpoint center, **clip-median shoulder width**
  scale, then whole-sequence standardization to zero mean / unit variance. Motivation: frame-wise
  scaling produced coordinates up to ~500x on WSLP clips; train feature sd 1.99 / p99.9 3.29 vs test
  3.04 / 13.92 under frame-wise scaling (Sec. 4.2).
- **Architecture**: linear projection, two stride-2 convolutions (temporal /4, ~9-frame receptive
  field), LayerNorm, learned scalar initialised to the mean T5 token-embedding norm (~300 for
  flan-t5-base; without it initial loss ~609), into flan-t5-base via `inputs_embeds`. Frontend 6.1M params.
- **Grounding loss**: target sentence encoded by the **same** T5 encoder; mean-pool + L2 normalise
  both; one-directional InfoNCE pose->text over in-batch negatives, tau 0.07, lambda 0.5 (Eq. 1-2).
  Text branch removed at inference.
- **Training**: AdamW, frontend LR 1e-4, T5 LR 3e-5 (one shared LR 1e-4 diverged: loss 5.8 -> 15.1),
  cosine with 8% warmup, batch 64, 14 epochs, bf16, 1x B200 ~60 min/model.
- **Results (dev, Table 3, chrF 0-1)**: CE only 0.102; + contrastive 0.121; + clip normalization
  0.128. Seeds (Tables 4-5): with norm 0.128+-0.003, without 0.113+-0.008; norm better in 3/3 seeds.
  Retrieval R@10 (Table 9, pool 1,940): CE-only 0.0057 (chance 0.0052), contrastive 0.0567,
  + norm 0.1964.
- **Single-run ablations (Table 6)**: velocity features 0.121 (= reference), augmentation 0.116,
  flan-t5-large 0.106, masked-pose pretraining 0.118. Reported as unresolved (within seed range).
- **Controls (Table 8, official test)**: one fixed sentence chrF 0.14; register-matched fixed sentence
  0.15; random training sentence 0.13; submitted system 0.16. Output-length sweep of one checkpoint
  moves chrF 0.13 -> 0.15 (Table 7).
- **Limitations stated**: low absolute quality (BLEU 0.00 official), dev does not predict test ranking,
  register token relies on uid pattern. Code: github.com/gyan-shrestha/WSLP-2026-SLT; no LICENSE file seen.
- **Relevance**: the strongest evidence in this list for a specific intervention: contrastive grounding
  moves a CE-only model from chance-level retrieval to clearly above chance. Clip-median scale
  addressed a problem that our audit shows is mostly absent in iSign (see diagnostics report).

## 2. Dhamecha, Chandaliya & Mishra, Temporal Motion Features (arXiv 2609.12993v1, WSLP 2026 system)

- **Data**: iSign poses v1.1 **part AD only**, 18,867 clips; 16,980 train / 1,887 random 10% held out.
- **Inputs**: 33 body + 2x21 hands, xyz + confidence = 300-d per frame, truncated/padded to 500
  frames, "normalized per example" (method not described).
- **Motion**: m_t = x_t - x_{t-1}, m_0 = 0, concatenated -> 600-d. Confidence channels are differenced
  too; no handling of invalid landmarks described.
- **Model**: per-frame MLP (Linear -> 256 -> ReLU -> dropout -> d_model) into T5; full fine-tune.
- **Training**: AdamW, constant LR 5e-4 (authors note the intended warmup was not applied), batch 16
  x accumulation 2, fp16, 10 epochs (T5-large: 3).
- **Results (Table 1, single run each)**: BLEU T5-small 0.189, + motion 0.298; chrF 14.44 -> 14.73;
  ROUGE-L 8.14 -> 7.67. No shuffle or input-independent control. Ranked 5th of 5 on official test.
- **Assessment**: weak evidence. One seed, small random-split subset, metric differences far below the
  seed variation reported by paper 1, ROUGE-L goes down. Contradicted by paper 1's null velocity result.

## 3. Ahmed & Mishra, ISLiM (WSLP 2026, pp. 18-31)

- **Data**: full iSign with PoseStitch text processing; own 90/5/5 random per-clip split (no PoseStitch
  split available). Val 6,302 / test 6,304 (Table 2).
- **Inputs**: 94 landmarks (21 per hand, 6 upper-body, 46 face mesh) x (x, y, z, visibility) = 376-d;
  per-video per-axis min-max to [0,1]; sub-sampled/padded to 128 frames.
- **Architecture**: two Conv1d (kernel 5, 376->256->256) -> 512 projection + learned positions ->
  4-layer Transformer encoder -> full 128-frame sequence into pretrained T5-small (code passes it as
  `inputs_embeds`, so the T5 encoder still runs; README: 14.5M visual encoder, ~75M total).
- **Objective**: full iSign trained with **CE only** (label smoothing 0.1) for 142 epochs (converged by
  ~103); small-data runs use CE + 1.0 CLIP + 0.05 SBERT semantic + 0.01 entropy, and the paper states
  CE-only training "regularly collapses" below ~15K samples (Sec. 3.5). Effective batch 16, fp16,
  ~90 GPU-hours on full iSign.
- **Results**: iSign test sacreBLEU-4 5.84 [5.53, 6.15], BLEU-1 22.33, ROUGE-L 20.12, chrF++ 20.48,
  sentence zero-BLEU 21.3% (Table 2). Seed variability not reported. No input-shuffle control;
  appendix C zeroes channels at inference (visibility or face zeroing "collapses" the model).
- **Assessment**: the closest architecture to Phase C, but the headline number comes from a random
  clip split with rare-word `<UNK>` replacement, so it is not a target we can compare against. The
  ~142-epoch budget versus our 2.6 epochs is the more transferable observation.
- Code: github.com/ahmedshoaib/ISLiM, Apache-2.0.

## 4. Joshi et al., iSign benchmark (Findings of ACL 2024, pp. 10827-10844)

- Split: 80/10/10 train/val/test for Tasks 1-2 (App. B); grouping not described.
- Pose baseline inputs: 75 MediaPipe keypoints (no face mesh), frame normalization by shoulder midpoint
  and nose-to-shoulder-midpoint distance.
- T5 recipe: AdamW LR 1e-4, batch 32 (small/base), T5 layers frozen and embeddings fine-tuned for up to
  40 epochs, then whole model at reduced LR.
- **Table 6 SignPose-to-Text** (BLEU-4 / ROUGE-L): T5-small 0.8 / 16.46; T5-base 1.47 / 16.67;
  T5-large 0.09 / 19.11; SLT transformer 0.36 / 7.60. BLEU/ROUGE implementations not stated.
- Human check: a signer translated 593 pairs; BLEU-4 69.3 and ROUGE-L 81.9 against dataset references.

## 5. PoseStitch-SLT (EMNLP 2025)

Read from the arXiv HTML version (arXiv:2511.00270v1, 31 Oct 2025; accepted EMNLP 2025 main), not
the ACL PDF.

- **Synthetic data**: isolated-sign poses from CISLR (ISL, ~4.5K words) and WLASL (ASL, ~2K words),
  76 MediaPipe keypoints (2D). Sentences from BLiMP templates or from the BPCC bitext corpus filtered
  to >90% lexicon coverage; short sentences merged to match iSign length distributions. **English
  word order is used as a proxy; no ISL grammar** (same-order and random-order variants).
  Word segments concatenated with boundary smoothing; low-confidence keypoints filled from the
  nearest frame. Up to 22.2M synthetic pairs (BLiMP-ISL), 1.64M for BPCC-ISL (Table 3).
- **Model**: BERT-style encoder on pose + GPT-2-style decoder (4+4 layers, hidden 512, BPE 15K),
  not T5. Single blended curriculum: synthetic only at start, real-data share rising linearly to
  85% at 60K steps.
- **iSign split**: 99,923 / 5,653 / 6,069 (train/val/test); how test sentences are isolated from the
  synthetic lexicon/templates is not described. Text post-processing replaces names and words with
  frequency <3 by placeholders.
- **Results (iSign test, Tables 1/8, their BLEU)**: no pretraining BLEU-4 0.64; best (BPCC, same
  order) 3.43; sacreBLEU of the best model (Table 13) BLEU-4 1.37. ROUGE-L test: no pretraining 1.45
  (dev ROUGE-1 9.23; the gap is unexplained), best 14.41.
- **Limitations stated**: 2-4.5K-word lexicons, English word order, simple architecture.
  Code: github.com/Exploration-Lab/PoseStich-SLT (license not checked); paper CC BY-NC-SA 4.0.
- **Relevance to Phase 2 reuse**: needs a large ISL isolated-sign lexicon with compatible keypoints
  (CISLR-scale). Its gains rest on English-order synthetic sentences, which the owner's directive
  rules out as a stand-in for ISL grammar; any adaptation must treat word order as an explicit,
  tested assumption. Deferred, as instructed.

## 6. Zhou et al., GFSLT-VLP (ICCV 2023, arXiv 2307.14768)

- Stage 1: CLIP-style symmetric contrastive loss between visual encoder [CLS] and text encoder
  (mBART encoder, pretrained, fine-tuned) plus masked self-supervised text decoding; stage 2:
  translation initialised from stage 1. Visual encoder: ResNet18 per frame (RGB-specific) ->
  two Conv1D-BN-ReLU-MaxPool temporal blocks (T/4) -> Transformer.
- PHOENIX14T BLEU-4 dev/test (Table 3): no VLP 19.84/19.66; VLP only 20.12/19.77; VLP + augmentation
  22.05/21.23; full 22.12/21.44. The contrastive term alone is not isolated; most of the gain appears
  with augmentation.
- Transferable: staged visual-language alignment and the temporal-conv + downsampling frontend. Not
  transferable: ResNet RGB features, image augmentation, a closed-domain benchmark.

## 7. Findings of the WSLP 2026 shared tasks (pp. 11-17)

- SLT task: iSign (118k pairs) for training plus a hidden collection from disjoint videos; metrics BLEU,
  ROUGE, chrF; leaderboard chrF range 0.13-0.17 with BLEU <= 0.02 for all five systems. The report itself
  notes that BLEU can be zero while chrF stays small and length-sensitive.

## Comparison matrix

| | Ours (baseline) | Grounding | Motion | ISLiM |
|---|---|---|---|---|
| Landmarks | body 33 img + 33 world, 42 hand, 68 face; xyz | 103, 2D | 75, xyz+conf | 94, xyz+vis |
| Normalization | per-frame shoulder center + scale | per-frame center, clip-median scale, standardize | per example | per-video min-max |
| Temporal res. | 25 fps -> 12.5 (pair pooling) | 25 fps, conv /4 | 25 fps | resample to 128 frames |
| Frontend | per-frame linear per modality, linear fusion | linear + 2 stride-2 convs | per-frame MLP | 2 convs + 4-layer Transformer |
| Text model | T5-small enc+dec | flan-t5-base | T5-small/base/large | T5-small |
| Extra loss | none | shared-encoder InfoNCE (0.5) | none | CE only on full data |
| Epochs | 2.6 (paused) | 14 | 10 | 142 |

## What this implies for our plan

1. Supported by controlled evidence: contrastive grounding (paper 1: retrieval from chance to clearly
   above chance, chrF gain larger than seed range). Worth testing early, not only after motion work.
2. Weak or contradicted: velocity features (paper 1 null; paper 2 single-seed on a small random split).
   Our diagnostics show the trained model is almost insensitive to frame order, which makes explicit
   local temporal modelling (Conv1D) a more direct test than velocity channels alone.
3. Convolutional temporal downsampling is used by papers 1, 3 and 6; our fixed pair-averaging is a
   non-learned version. A learned stride-2 conv replacing pair pooling is a cheap, literature-backed variant.
4. Training budget matters: published working systems train 14-142 epochs; our baseline is at 2.6.
5. Degenerate targets (digits, single letters, "blank"): removed by paper 1; 3.2% of our train set.
