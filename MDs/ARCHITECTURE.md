# SignBridge — System Architecture

## Overview

SignBridge is a real-time, bidirectional sign language interpreter supporting ISL (Indian Sign Language) and NGT (Nederlandse Gebarentaal / Dutch Sign Language). The system is designed as a production-ready, fully decoupled application with a Python ML backend and a React TypeScript frontend communicating over WebSocket for real-time inference.

> **Status (2026-12).** Two recognition paths exist. Phases 1-2 built an
> isolated-sign classifier (MediaPipe 130-d keypoints, 30-frame windows,
> CNN + BiLSTM, 265 ISL classes). Phase 3 replaced the planned
> classifier → word accumulator → IndicBERT/BERTje chain for continuous
> signing with a direct pose-to-English translator (see
> [Phase 3 translation core](#phase-3-translation-core-signbridgebackendphase3)).
> Layers 3-5 below describe the isolated-sign design; Layers 4 and 5 are
> superseded for continuous signing. The API, frontend and reverse mode are
> still planned (Phases 4-5).

---

## High-level system diagram

```
┌─────────────────────────────────────────────────────────────┐
│                        FRONTEND (React)                      │
│                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │  Webcam feed │    │  Sentence UI │    │ Sign animator│  │
│  │  + skeleton  │    │  (live build)│    │ (reverse mode│  │
│  │  canvas      │    │              │    │              │  │
│  └──────┬───────┘    └──────▲───────┘    └──────▲───────┘  │
│         │                   │                   │           │
│         └──────────WebSocket (ws://localhost:8000/ws)───────┘
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────▼───────────────────────────────┐
│                       BACKEND (FastAPI)                      │
│                                                             │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────────┐ │
│  │  Pose layer │  │   ML layer   │  │     NLP layer      │ │
│  │  MediaPipe  │→ │  CNN + LSTM  │→ │IndicBERT / BERTje  │ │
│  │  Holistic   │  │  classifier  │  │sentence constructor│ │
│  └─────────────┘  └──────────────┘  └────────────────────┘ │
│                                              │               │
│                         ┌────────────────────▼─────────┐    │
│                         │       Output layer            │    │
│                         │  TTS + Display + Animation    │    │
│                         └───────────────────────────────┘    │
└──────────────────────────────────────────────────────────────┘
```

---

## Layer-by-layer breakdown

### Layer 1 — Pose extraction (`backend/pose/`)

**Technology:** MediaPipe Holistic  
**Input:** Raw BGR video frame (H × W × 3)  
**Output:** Numpy array of shape (130,) — flattened keypoints

MediaPipe extracts three sets of landmarks per frame:
- 21 hand landmarks × 2 hands × 3 coordinates = 126 values
- 4 additional pose landmark values (shoulders, wrists for context)
- Total: 130 float32 values per frame

This runs fully on CPU, at 30fps on a modern laptop. No GPU required at this layer.

```
frame (H×W×3) → MediaPipe Holistic → 130 keypoints (x, y, z per landmark)
```

Key module: `backend/pose/extractor.py` → `KeypointExtractor` class

---

### Layer 2 — Frame buffer (`backend/pose/buffer.py`)

**Technology:** Pure Python / NumPy  
**Input:** Stream of (130,) keypoint vectors  
**Output:** Tensor of shape (30, 130) when window is full

A sliding window of 30 frames is maintained. When the buffer is full, it fires the sequence to the ML layer. The window advances by 15 frames (50% overlap) to catch signs that start mid-window.

```
keypoint_t0, keypoint_t1, ... keypoint_t29 → [30 × 130] tensor
```

---

### Layer 3 — ML model (`backend/ml/`)

**Technology:** PyTorch  
**Architecture:** 1D CNN + LSTM hybrid

```
Input: [batch, 30, 130]
         ↓
1D CNN (across feature dim per timestep)
  Conv1D(130 → 64, kernel=3) → BatchNorm → ReLU
  Conv1D(64 → 128, kernel=3) → BatchNorm → ReLU
  → Output: [batch, 30, 128]
         ↓
LSTM (across time dim)
  LSTM(128, hidden=256, layers=2, dropout=0.3)
  → Take last hidden state: [batch, 256]
         ↓
Classifier head
  Linear(256 → 512) → ReLU → Dropout(0.5)
  Linear(512 → num_classes)
  → Softmax
         ↓
Output: probability distribution over sign vocabulary
```

Two separate model instances are loaded at startup:
- `isl_model.pt` — trained on INCLUDE + ISL-CSLRT + self-recorded ISL signs
- `ngt_model.pt` — trained on Corpus NGT

Active model is swapped based on language toggle from frontend.

---

### Layer 4 — Word accumulator (`backend/ml/inference/accumulator.py`) — superseded for continuous signing

**Technology:** Pure Python  
**Input:** Stream of (sign_label, confidence) tuples  
**Output:** Committed word list

Rules:
- Confidence threshold: 0.85 (configurable in `config.yaml`)
- A sign is committed when it appears in 2 consecutive windows above threshold
- Pause detection: if no sign is detected for 1.5 seconds, sentence is finalised
- Duplicate suppression: same sign cannot be committed twice consecutively

---

### Layer 5 — NLP sentence construction (`backend/nlp/`) — superseded by the Phase 3 translator

**Technology:** HuggingFace Transformers  
**Models:**
- ISL → IndicBERT (ai4bharat/indic-bert) fine-tuned on ISL grammar corpus
- NGT → BERTje (GroNLP/bert-base-dutch-cased) fine-tuned on NGT grammar corpus

**Input:** Raw word list following sign language grammar order  
**Output:** Grammatically correct natural language sentence

ISL and NGT have their own grammar rules (topic-comment structure, different word order than English/Dutch). The fine-tuned transformers handle this sequence-to-sequence correction.

---

### Layer 6 — Output (`backend/tts/` and `backend/api/`)

Three parallel outputs sent back to frontend via WebSocket:

1. **Display text** — constructed sentence string
2. **Audio** — gTTS generates MP3 bytes, streamed to frontend
3. **Sign animation data** — for reverse mode, JSON array of keypoint sequences

---

### Layer 7 — Frontend (`frontend/`)

**Technology:** React 18, TypeScript, Tailwind CSS, Zustand

**Key components:**
- `CameraView` — getUserMedia webcam feed + canvas skeleton overlay drawn with requestAnimationFrame
- `SentencePanel` — live word-by-word sentence construction with typewriter animation
- `LanguageToggle` — ISL / NGT switch, fires language change event to backend
- `ReverseMode` — text input → sign animation player
- `SkeletonOverlay` — draws MediaPipe keypoints on canvas using frontend-side MediaPipe (for low-latency visual feedback, separate from backend processing)

**WebSocket message schema:**

Frontend → Backend (every frame):
```json
{ "type": "frame", "data": "<base64 JPEG>", "language": "ISL" }
```

Backend → Frontend (on recognition):
```json
{
  "type": "recognition",
  "word": "water",
  "confidence": 0.94,
  "sentence": "I want water",
  "audio_b64": "<base64 MP3>"
}
```

---

## Phase 3 translation core (`signbridge/backend/phase3/`)

Continuous ISL sentence translation, trained on iSign v1.1 (127,237
sentence clips with English targets). Full record:
`signbridge/docs/phases/PHASE_3.md`; experiment evidence:
`signbridge/docs/phase3/`.

```mermaid
flowchart TD
    A[".pose clip: 576 MediaPipe points + confidence"] --> B["PosePreprocessor"]
    B --> B1["named components → body 66 pts (image + world), hands 42, face 68-pt subset"]
    B1 --> B2["validity-aware resample to 25 fps"]
    B2 --> B3["confidence ≥ 0.5 validity masks; shoulder-midpoint / shoulder-width normalisation"]
    B3 --> B4["mask-aware 2x temporal pooling (12.5 fps)"]
    B4 --> C["ModalityEncoder ×3: coords + validity → 128-d each"]
    C --> D["modality dropout (train) → fusion 384 → 384"]
    D --> E["optional TemporalEncoder: residual masked Conv1D blocks"]
    E --> F["PoseAdapter 384 → 512"]
    F --> G["T5-small encoder (inputs_embeds, attention mask)"]
    G --> H["T5-small decoder → beam search (4)"]
    H --> I["English"]
    G -. "training only" .-> J["pose-text InfoNCE: pooled pose states vs T5-encoded target text"]
    I --> K["MarianMT / NLLB → hi, mr, nl, es, fr, de"]
    K --> L["gTTS → MP3"]
```

| Component | Module | Notes |
|---|---|---|
| Data pipeline | `data/archive_extractor.py`, `manifest_builder.py`, `source_groups.py`, `clean_manifest.py` | Source-group split (no source video in two splits); corrected grouping covers the dictionary uid family; quarantine for clips whose source straddled splits |
| Preprocessing | `data/preprocessor.py` | Separate validity tensors carried into the model; undetected points never interpolated into real positions |
| Datasets | `data/isign_dataset.py`, `data/cached_dataset.py`, `data/batch_sampler.py` | Lazy per-file loading, or versioned SSD feature cache; length-bucketed batches |
| Model | `models/pose_encoder.py`, `models/translator.py`, `models/temporal.py`, `models/alignment.py` | `ModelVariant` makes temporal blocks and alignment configurable; default = baseline module tree |
| Training | `training/trainer.py`, `training/pilot.py`, `training/scheduler.py` | AdamW, pose LR 1e-3 / T5 LR 1e-4, warmup + inverse-sqrt, bf16, gradient checkpointing, clip 1.0, label smoothing 0.1 |
| Evaluation | `evaluation/evaluator.py`, `evaluation/beam_search.py`, `evaluation/grounding.py` | Translation metrics plus grounding: intervention NLL with source-clustered CIs, retrieval, generation health |
| Output | `multilingual/`, `inference/` | Translation, TTS, session pipeline with per-stage latency |

**Grounding is the design constraint.** The first full run produced fluent,
input-independent English. Changes to the core are therefore accepted only
after controlled, source-disjoint experiments show that the output depends
more on the signing (wrong-clip and same-source NLL gaps, retrieval) without
an unexplained loss in translation quality. Larger visual Transformers,
GNNs or larger language models are not added without such evidence.

---

## Data flow — forward mode (signing → text)

```
1. Webcam captures frame at 30fps
2. Frontend sends frame to backend via WebSocket
3. Backend pose extractor runs MediaPipe → 130 keypoints
4. Frame buffer accumulates 30 frames → [30×130] tensor
5. CNN+LSTM model infers sign label + confidence
6. Accumulator commits word when threshold met
7. NLP layer constructs sentence from word list
8. Backend sends {word, sentence, audio} back to frontend
9. Frontend updates sentence panel + plays audio
```

## Data flow — reverse mode (text → sign animation)

```
1. User types sentence in reverse mode panel
2. Frontend sends sentence to REST endpoint POST /api/v1/reverse
3. Backend NLP layer tokenises sentence into sign vocabulary words
4. Keypoint library looks up reference sequences for each word
5. Backend returns ordered array of keypoint sequences
6. Frontend animates skeleton frame-by-frame on canvas
```

---

## Deployment architecture (future)

```
┌─────────────┐     ┌──────────────┐     ┌──────────────┐
│   Vercel    │     │  Railway /   │     │  Hugging     │
│  (Frontend) │────▶│  Render      │────▶│  Face Hub    │
│             │     │  (FastAPI)   │     │  (Models)    │
└─────────────┘     └──────────────┘     └──────────────┘
```

Frontend is fully static — deployable to Vercel/Netlify with zero config.  
Backend is containerised via Docker — deployable to any cloud with GPU support.  
Model weights hosted on HuggingFace Hub, pulled at container startup.

---

## Technology decisions log

| Decision | Choice | Reason |
|---|---|---|
| ML framework | PyTorch | More flexible than Keras for custom architectures |
| Pose library | MediaPipe | Runs on CPU, 30fps, no setup overhead |
| Backend framework | FastAPI | Native async, WebSocket support, auto OpenAPI docs |
| Frontend state | Zustand | Simpler than Redux, enough for this scale |
| NLP — ISL | IndicBERT | Best multilingual Indian language model available |
| NLP — NGT | BERTje | Best Dutch BERT model, Radboud University |
| Styling | Tailwind | Utility-first, consistent design system |
| Model format | PyTorch .pt | Faster loading than ONNX for development phase |
| Continuous translation core (Phase 3) | Pose encoders + adapter into pretrained T5-small | Pretrained decoder supplies fluent English; small enough for an 8 GB laptop GPU; replaced a from-scratch 6+4-layer Transformer |
| Mixed precision (Phase 3) | bf16 | T5 overflows in fp16 |
| Learning rates (Phase 3) | Pose side 1e-3, T5 1e-4 | Pose stack is trained from scratch; T5 is only nudged so its language ability survives |
| Splits (Phase 3) | Source-video grouped, with quarantine | Clips from one video share signer and context; random splits overstate scores |
| Grounding objective (Phase 3, current lead) | Shared-T5 pose-text InfoNCE (λ 0.5, τ 0.07) | Improved every grounding measure across 3 seeds at 5K clips; being confirmed at 20K; frozen-text alignment and hard negatives were not better |
