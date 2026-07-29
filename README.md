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

---
## Experimental & Training Configurations

Default training parameters (MSR-VTT dataset):

| Parameter | Configuration Value |
| :--- | :--- |
| **Base Backbone** | ViT-B/16 |
| **Batch Size** | Train: 4 \| Val: 2 |
| **Learning Rate** | `1e-4` (Decay rate: `0.9`) |
| **Max Frames ($V_L$)** | 4 frames |
| **Max Text Length ($T_L$)** | 32 words (Context length: 77 tokens) |
| **Image Resolution** | 224 × 224 |
| **Encoder Layers** | Video Branch: 12 \| Text Branch: 12 |
| **Cross-Attention Config** | 4 Hidden Layers, 512 Hidden Size, 8 Heads, 2048 FFN Dim |
| **Newly Initialized Weights** | `global_mat_weight`, `local_mat_weight`, `frame_logit_weight`, `word_logit_weight`, `frame_mat_weight`, `word_mat_weight` |

---

## Experimental Results

Experimental evaluation on **MSR-VTT** across Text-to-Video (T2V) and Video-to-Text (V2T) retrieval tasks:

### Text-to-Video Retrieval (T2V)
* **R@1**: 22.0%
* **R@5**: 62.0%
* **R@10**: 76.0%
* **Median Rank (Median R)**: 4.0
* **Mean Rank (Mean R)**: 8.8

### Video-to-Text Retrieval (V2T)
* **R@1**: 6.0%
* **R@5**: 18.0%
* **R@10**: 36.0%
* **Median Rank (Median R)**: 13.0
* **Mean Rank (Mean R)**: 17.5

