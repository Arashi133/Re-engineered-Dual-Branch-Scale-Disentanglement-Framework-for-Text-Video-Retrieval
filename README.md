# Re-Engineered Dual-Branch Scale Disentanglement Framework for Text-Video Retrieval

Implementation of the **Re-Engineered Dual-Branch Scale Disentanglement Framework**, integrating **X-CLIP** and **TS2-Net** backbones for fine- and coarse-grained cross-modal retrieval.

---

## Overview

Text-video retrieval requires aligning complex spatio-temporal dynamics in videos with structured semantics in natural language. Conventional cross-modal alignment methods often fail by conflating fine-grained frame/word dynamics with coarse global sentence/video semantics.

This framework solves this problem using a **Plug-and-Play Dual-Branch Scale Disentanglement** architecture:
* **Dual Temporal Encoders ($Enc_{local}$ & $Enc_{global}$)**: Separates frame-level video representations into localized frame-word interactions and global sentence-video features.
* **Alignment Projection**: Maps text features through multi-layer perception (MLP) projections into independent latent spaces corresponding to local and global scales.
* **Plug-and-Play Integration**: Integrates seamlessly into established architectures like **X-CLIP** (Multi-Grained Contrastive Learning & AOSM) and **TS2-Net** (Token Shift & Token Selection Transformers) without increasing inference latency.

---

## Architecture & Methodology
```text
                               ┌───────────────────────────┐
                               │        Input Video        │
                               └─────────────┬─────────────┘
                                             │
                                   ┌─────────┴─────────┐
                                   │   Frame Encoder   │ (ViT-B/16 / Token Shift)
                                   └────┬─────────┬────┘
                                        │         │
                 ┌──────────────────────┘         └──────────────────────┐
                 ▼                                                       ▼
  ┌─────────────────────────────┐                         ┌─────────────────────────────┐
  │ Local Temporal Encoder      │                         │ Global Temporal Encoder     │
  │ ($Enc_{local}$)             │                         │ ($Enc_{global}$)            │
  └──────────────┬──────────────┘                         └──────────────┬──────────────┘
                 │ ($V_L$)                                               │ ($V_G$)
                 ▼                                                       ▼
  ┌─────────────────────────────┐                         ┌─────────────────────────────┐
  │ Local Alignment             │                         │ Global Alignment            │
  │ (Frame-Word Matching)       │                         │ (Sentence-Video Matching)   │
  └──────────────┬──────────────┘                         └──────────────┬──────────────┘
                 │                                                       │
                 └───────────────────────┬───────────────────────────────┘
                                         ▼
                   ┌───────────────────────────────────────────┐
                   │   Total Loss ($\mathcal{L}_{total}$)      │
                   │ $\mathcal{L}_{local} + \mathcal{L}_{global}$│
                   └───────────────────────────────────────────┘
```

### Integrated Backbones

1. **X-CLIP Integration**:
   * **Multi-Grained Matching**: Evaluates four similarity levels (Video-Sentence, Frame-Word, Video-Word, and Sentence-Frame).
   * **AOSM (Attention Over Similarity Matrix)**: Automatically filters uninformative frames and words by applying attention mechanisms over similarity matrices.
2. **TS2-Net Integration**:
   * **Token Shift Transformer**: Shifts spatial tokens across adjacent frames to capture subtle temporal movements while preserving local details.
   * **Token Selection Transformer**: Selects top-$K$ informative tokens per frame to eliminate background noise.

---

## Loss Formulation

The scale disentanglement learning objective minimizes the joint cross-entropy loss over both granularities:

$$\mathcal{L}_{total} = \mathcal{L}_{local} + \mathcal{L}_{global}$$

* **$\mathcal{L}_{local}$**: Measures fine-grained frame-to-word cross-entropy loss using local representations ($V_L, T_L$).
* **$\mathcal{L}_{global}$**: Measures coarse-grained global alignment loss using mean-pooled video representations and the text `[EOS]` token.
