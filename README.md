# MuseAI — Intelligent Virtual Museum of Ancient Egypt

**Machine Learning Engineering Case Study: Open-Set Computer Vision, Pairwise Neural-Ranked Bilingual RAG, Personalized Tour Ranking & MLOps**

Graduation Project — Digital Egypt Pioneers Initiative (DEPI), Round 5 | Microsoft Machine Learning Engineer Track

> 📌 **Repository Scope (Technical Showcase):** To protect academic and project intellectual property, the implementation source code and trained model weights are maintained in a private repository. This public repository documents the ML system architecture, neural network specifications, evaluation benchmarks, and REST inference contracts. Live code walkthroughs are available upon request for hiring teams and technical interviews.

## Team

MuseAI is a team project. Supervised by **Eng. Aya Abdallah**.

| Member | Ownership |
| --- | --- |
| Essam Salah Eldin Adel | Computer Vision & Visual Retrieval |
| Adel Mohamed Emam (Team Leader) | Algorithms, Backend & FastAPI |
| Doha Mohamed Abd Elmordy | Dataset Preparation & RAG |
| Malak Hany Ahmed Ebied | Visitor Analytics & Insights Dashboard |
| Menna Allah Yasser Mohamed | Adaptive Quizzes & Storytelling |
| Rowida Mohamed Zidan | MLOps, Model Registry & Verification |

## Project Overview

Static virtual museums present identical descriptions to every visitor, while naive AI wrappers can hallucinate historical facts or misclassify out-of-distribution photos with high confidence.

MuseAI is a source-grounded multimodal ML platform that abstains when evidence is missing. It unifies 11,158 canonical Ancient Egyptian artifact records curated from The Metropolitan Museum of Art, The Grand Egyptian Museum, The Global Egyptian Museum, The British Museum, The Cleveland Museum of Art, and the University of Bonn. It is designed to run 100% locally on CPU behind an interactive 3D museum client.

## Pretrained Backbones vs. Task-Specific Networks

Pretrained weights are used as frozen backbones. The task-specific networks, training loops, hard-negative mining pipelines and verification logic were designed and trained by the team on top of them.

- **Computer Vision (PyTorch):** DINOv2 ViT-S/14 is used as a frozen 384-d visual backbone. The four downstream networks are `ArtifactMetricNet` (channel-gated residual metric projection), `OpenSetGateNet` (9-feature margin/Z-score residual MLP rejection gate), `ArtifactResNet` (4-stage Squeeze-and-Excitation CNN with no pretrained weights) and `CategoryFusionNet` (learned sigmoid ViT+CNN fusion), together with EXIF/lighting preprocessing, multi-orientation indexing and dual-consensus inference logic.
- **RAG Ranking & Grounding (Keras & Python):** Over frozen Multilingual MiniLM-L12-v2 embeddings, a local Qwen2.5-Instruct GGUF model (3B by default, 7B optional) and MarianMT translation, the team built the 17-signal feature pipeline, the Pairwise Keras Neural Re-Ranker (Normalization → Dense 32 → Dense 16 → 1, trained with hard-negative mining), the hybrid IDF lexical + entity-alias scorer, and the post-generation citation, numeric and terminology validators.

## Evaluated ML Capabilities Summary

| ML Subsystem | Neural & Algorithmic Stack | Held-Out Evaluation Metric |
| --- | --- | --- |
| Computer Vision & Open-Set Search | Frozen DINOv2 ViT-S/14 (384-d) + ArtifactMetricNet + OpenSetGateNet + CategoryFusionNet (ViT + SE-ResNet) | 94.6% 4-category accuracy (86.4% Macro-F1) · Unseen-view Top-1 44% → 59% (Top-5 73%) · Open-set gate: 50/52 unknowns rejected, 90.6% precision on accepted matches |
| Grounded Bilingual RAG (AR/EN) | Multilingual MiniLM-L12-v2 + FAISS IndexFlatIP + Hybrid IDF/Alias Scorer + 17-Feature Pairwise Keras Re-Ranker + Qwen2.5-Instruct (GGUF) | 48/48 Hit@1 on a reviewed catalog regression set (up from 25/48) · Validation MRR@10 0.476 → 1.000 on 66 queries (see evaluation notes) |
| Personalized Tour Recommender | Metadata-weighted sublinear TF-IDF (1–2 n-grams) + cosine similarity + class/period/material boost + diversity filter | 96.67% class/period alignment over 30 test cases · 35.40 ms per inference · 0.0% failure rate |
| Cited Storytelling & Quizzes | Multi-artifact evidence-policy narrative generator + session-persisted quiz engine (Simple / Normal / Detailed) | 100% source-linked museum citations; constrained to explored artifacts |
| ML Serving, MLOps & Analytics | FastAPI (11 OpenAPI 3.1 endpoints) + SHA-256 bundle verification + MLflow + SQLite telemetry + K-Means++ visitor clustering | 0.0% pipeline errors in recorded local runs; per-module latency and drift warning signals |

## 1. Computer Vision & Open-Set Visual Retrieval

![Computer Vision Architecture](cv_architecture.png)

Museum visitors upload cropped photos, angled views, harsh gallery shadows, or unrelated non-Egyptian images. The multi-stage vision pipeline separates three decisions: the category, the exact identity, and whether the match is trustworthy enough to show.

**Neural architecture breakdown**

- **Preprocessing & visual backbone:** EXIF-transposed RGB images letterboxed to 224×224 with ImageNet normalization, encoded by frozen Meta DINOv2 ViT-S/14 (12 Transformer blocks, 14×14 patch tokens) into L2-normalized 384-d descriptors across 15,823 reference views spanning 10,568 distinct artifact identities. A 4-angle orientation check (0°, 90°, 180°, 270°) runs when the upright cosine confidence is below 0.78.
- **Learned metric head (`ArtifactMetricNet`):** A channel-gated residual metric projection (LayerNorm(384) → Linear(96) → GELU → Linear(384) → Sigmoid residual gate, plus a 384→384 zero-initialized bottleneck and L2 normalization). It lifts Top-1 retrieval on unseen angles and simulated shadow views from 44.0% to 59.0% (Top-5: 73.0%).
- **Open-set rejection gate (`OpenSetGateNet`):** A 32-d LayerNorm-GELU residual MLP over 9 distribution and margin signals (raw cosine top-1 and margin, metric-space top-1 and margin, blended top-1/top-2/top-5 gaps, Z-score sharpness over the top-10 candidates, and raw-vs-metric top-1 consensus). It rejects 50/52 simulated out-of-distribution inputs with 90.6% precision on accepted matches.
- **Dual-branch category classifier (`CategoryFusionNet`):** Combines DINOv2 semantic features (384→160) with local texture and shape features from the Squeeze-and-Excitation `ArtifactResNet` (4 residual stages 32→64→96→144→192 with ChannelGate, AvgPool ⊕ MaxPool → 384-d) through a learned sigmoid fusion gate (`v + 0.5 * g * c`). It reaches 94.6% accuracy over 4 categories (Statue, Coffin, Stela, Document) on 1,064 catalog images.

![Open-Set Rejection Live Inference](cv_openset_demo.png)

*Uploading an out-of-distribution photo of a modern desk mouse triggers `OpenSetGateNet` rejection (status: unknown, "No confident match yet") instead of forcing a false pharaonic classification.*

## 2. Grounded Bilingual RAG & Pairwise Neural Re-Ranker

![Grounded RAG & Re-Ranker Architecture](rag_architecture.png)

MuseAI answers free-form historical and artifact questions in English, Modern Standard Arabic and Egyptian Colloquial Arabic using a retrieval-then-verification architecture.

- **Standardization & sliding-window indexing:** 11,158 museum records cleaned and deduplicated (including reducing the raw 55-column Global Egyptian Museum export to 29 audit-ready ML columns while preserving provenance URLs). Catalog narratives are split into 100-token sliding windows (20-token overlap) and encoded into normalized 384-d vectors with `paraphrase-multilingual-MiniLM-L12-v2` inside FAISS `IndexFlatIP`.
- **Hybrid scorer:** Dense contextual cosine similarity (0.72 contextualized query + 0.28 raw query) combined with an inverted IDF lexical scorer (+0.24) and Pharaoh/Deity entity-alias boosting (+0.22), capped at 2 passages per source article for evidence diversity.
- **17-feature pairwise Keras re-ranker:** `Input(17) → Normalization → Dense(32, ReLU, L2=1e-4) → Dense(16, ReLU) → Dense(1)`, trained pairwise with hard-negative mining (each positive against the 12 highest-scoring baseline false positives plus 8 random negatives, `BinaryCrossentropy(from_logits=True)` on `score(pos) - score(neg)`).
- **Grounded local generation:** A local Qwen2.5-Instruct GGUF model (Q4_K_M; 3B default, 7B optional) with a local MarianMT bilingual pipeline and a domain terminology lexicon. Post-generation checks enforce valid `artifact_id`s, exact digit/date consistency and source attribution, and the system falls back to an insufficient-evidence answer when support is missing.

![English Grounded RAG Demo](rag_grounded_demo.png)

![Arabic Bilingual Grounded RAG Demo](arabic_rag_demo.png)

*Cross-lingual retrieval answering an Egyptian Arabic query ("قناع توت عنخ آمون مصنوع من إيه؟") from verified catalog evidence with a linked citation.*

## 3. Personalization, Serving & MLOps Monitoring

- **Cold-start personalized tours:** Sublinear 1–2 n-gram TF-IDF with cosine similarity, boosted by matching class (+0.20), historical period (+0.15) and material (+0.10), builds time-budgeted (10 / 15 / 30 / 45 min) routes in 35.40 ms.
- **Evidence-constrained storytelling & quizzes:** Visit narratives avoid unrecorded historical links between objects, and quizzes are generated only from artifacts the visitor explored (difficulty adapts at <50% and ≥80% accuracy).
- **FastAPI microservice & drift monitoring:** 11 typed OpenAPI 3.1 endpoints backed by SHA-256 model-bundle checksums, MLflow experiment tracking, SQLite request/session telemetry and K-Means++ visitor segmentation (k = 2..8 over 8 standardized interaction features).

![MLOps & Monitoring Dashboard](mlops_monitoring_demo.png)

## Documentation

- 📄 [Technical Architecture & ML Engineering Report](MuseAI_Documentation.pdf)
- 📊 [Evaluation benchmarks, feature schemas and REST API contracts](BENCHMARKS_AND_API_SPEC.md)

## Museum Data & Photogrammetry Attribution

Artifact metadata, historical references and 3D scans in the MuseAI research collection originate from documented museum archives including The Metropolitan Museum of Art, The Cleveland Museum of Art, The Grand Egyptian Museum, The Global Egyptian Museum, The British Museum (photogrammetric sculptures courtesy of Daniel Pett & Trustees of the British Museum), Fraunhofer IGD / CultLab3D, and the University of Bonn Egyptian Museum (Ta-ir-kap coffins & GV 175 lid scans by Matthias Lang, Philippe Pathé & Adriana Günzel).
