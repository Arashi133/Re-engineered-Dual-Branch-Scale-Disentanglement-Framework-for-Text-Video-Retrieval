# Re-Engineered Dual-Branch Scale Disentanglement Framework for Text-Video Retrieval

[![ScienceDirect](https://img.shields.io/badge/ScienceDirect-Elsevier-orange.svg)](https://doi.org/10.1016/j.patrec.2025.06.014)

Implementation of the paper named **Dual-Branch Scale Disentanglement Framework for Text-Video Retrieval**, integrating **X-CLIP** and **TS2-Net** backbones for fine- and coarse-grained cross-modal retrieval.

---

## Overview

Text-video retrieval requires aligning complex spatio-temporal dynamics in videos with structured semantics in natural language. Conventional cross-modal alignment methods often fail by conflating fine-grained frame/word dynamics with coarse global sentence/video semantics.

This framework solves this problem using a **Plug-and-Play Dual-Branch Scale Disentanglement** architecture:
* **Dual Temporal Encoders ($Enc_{local}$ & $Enc_{global}$)**: Separates frame-level video representations into localized frame-word interactions and global sentence-video features.
* **Alignment Projection**: Maps text features through multi-layer perception (MLP) projections into independent latent spaces corresponding to local and global scales.
* **Plug-and-Play Integration**: Integrates seamlessly into established architectures like **X-CLIP** (Multi-Grained Contrastive Learning & AOSM) and **TS2-Net** (Token Shift & Token Selection Transformers) without increasing inference latency.

---

## Architecture & Methodology
```mermaid
graph TD
    A[Input Video] --> B[Frame Encoder <br/> ViT-B/16 / Token Shift]
    B --> C[Local Temporal Encoder <br/> Enc_local]
    B --> D[Global Temporal Encoder <br/> Enc_global]
    C -->|V_L| E[Local Alignment <br/> Frame-Word Matching]
    D -->|V_G| F[Global Alignment <br/> Sentence-Video Matching]
    E --> G[Total Loss L_total = L_local + L_global]
    F --> G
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
