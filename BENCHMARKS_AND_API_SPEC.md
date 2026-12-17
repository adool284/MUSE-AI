# MuseAI — ML Evaluation Benchmarks & REST API Specification

This document provides the quantitative evaluation summaries, feature schemas, and FastAPI OpenAPI 3.1 service contracts for **MuseAI**.

---

## 1. Computer Vision Evaluation Summary

### A. 4-Category Heritage Classification (`CategoryFusionNet`)
- **Dataset:** `1,064` museum catalog images across 4 typological classes (*Statue*, *Coffin*, *Stela*, *Document*)
- **Architecture:** Gated fusion of frozen `DINOv2 ViT-S/14` (`384→160`) + Squeeze-and-Excitation `ArtifactResNet` (`384→96→160`)
- **Overall Accuracy:** **94.6%**
- **Macro-F1 Score:** **86.4%**
- **External check:** `71.2%` accuracy on `52` external images, which is lower than on catalog images and is reported for transparency

### B. Unseen-View Visual Retrieval (`ArtifactMetricNet`)
- **Index Scale:** `15,823` reference embeddings (`384-d`) spanning `10,568` distinct artifact identities
- **Held-Out Unseen Views (`100` multi-angle & lighting test queries):**
  - Raw `DINOv2` Cosine Baseline Top-1: `44 / 100` (**44.0%**)
  - Trained `ArtifactMetricNet` Top-1: `59 / 100` (**59.0%**, a lift of `+15` percentage points)
  - Trained `ArtifactMetricNet` Top-5: `73 / 100` (**73.0%**)
- **Subject Robustness Case Study (Ramesses II Lighting/Shadow Variants):** `18 / 20` correct subject associations across 4 base photographs under simulated gallery shadow and glass-case glare.

### C. Open-Set Rejection Gate (`OpenSetGateNet`)
- **Input Vector (`9` features):**
  1. `blend_top1` (blended cosine + metric + color similarity)
  2. `blend_top1 - blend_top2` (top-2 margin)
  3. `blend_top1 - blend_top5` (top-5 spread)
  4. `blend_zscore` (sharpness over top-10 candidate mean/std)
  5. `raw_top1` (`DINOv2` cosine top-1)
  6. `raw_top1 - raw_top2`
  7. `metric_top1` (`ArtifactMetricNet` top-1)
  8. `metric_top1 - metric_top2`
  9. `agree_top1` (binary indicator of raw vs. metric top-1 consensus)
- **Open-Set Calibration Outcome (threshold `0.63`, test split: `52` known views + `52` simulated unknowns):**
  - Simulated unknowns rejected: **50 / 52** (**96.2% specificity**)
  - Precision among accepted identifications: **90.6%** (`29` correct of `32` accepted)
  - Coverage of known views: `29 / 52` accepted. The threshold is a deliberate precision-first operating point, so steep-angle or heavily shadowed known views are abstained on rather than guessed.

---

## 2. Grounded RAG & Pairwise Neural Re-Ranker Ablation

### A. Validation Set Comparison (`66` Held-Out Queries · `test_used_for_selection = false`)

| Metric | Baseline Retrieval (`FAISS` + Lexical) | Pairwise Keras Neural Re-Ranker | Absolute Uplift |
| --- | --- | --- | --- |
| **Hit@1** | `36.36%` | **100.00%** | `+63.64` points |
| **Hit@5** | `60.61%` | **100.00%** | `+39.39` points |
| **MRR@10** | `0.4761` | **1.0000** | `+0.5239` |
| **nDCG@5** | `0.3340` | **1.0000** | `+0.6660` |
| **Candidate Recall@60** | `100.00%` | **100.00%** | — |

### B. Multi-Stage Catalog Ranking Progression (`48` Reviewed Constrained Cases)
1. **Baseline Vector Retrieval:** `25 / 48` (`52.1%` Hit@1)
2. **Initial Learned Pairwise Ranker:** `44 / 48` (`91.7%` Hit@1)
3. **Reviewed Constrained Pairwise Ranker (`catalog_constraints_v2_17`):** **`48 / 48` (`100.0%` Hit@1)**

> **Evaluation note:** The 48 cases form a reviewed regression suite whose labels were revised after the initial evaluation, so it is not an independent test. Relevance labels are catalog predicates that are closely related to the engineered match features, which is why the validation scores above are saturated. These results show that the ranker and the constraint layer work together on the catalog, and an independent question set is the next evaluation step.

---

## 3. Personalized Tour Recommender Evaluation

- **Test Suite:** `30` diverse visitor persona/interest/time-budget scenarios
- **Class / Period Alignment Hit Rate:** **96.67%** (`29 / 30`). Alignment uses the same class and period signals the recommender boosts, so it is a consistency check and not a user-preference study.
- **Median Inference Latency (CPU):** **35.40 ms**
- **Failure Rate:** **0.00%** (deterministic cold-start support with zero prior visit history required)

---

## 4. Scope & Limitations

- Computer vision tests use catalog and simulated views. Evaluation with real visitor photos is the next step.
- The open-set gate favors precision over coverage (see section 1C).
- The RAG answer path runs a local LLM on CPU, so free-form answers are slower than direct catalog-field answers.

---

## 5. FastAPI ML Service Contracts (`OpenAPI 3.1`)

| Method & Endpoint | ML Module | Purpose & Key Payload Fields |
| --- | --- | --- |
| `POST /v1/session` | Auth / Telemetry | Issues HTTP-only signed session cookie for privacy-safe anonymous visitor tracking |
| `GET /v1/health` | MLOps | Verifies SQLite database & service readiness (`{"status": "ok"}`) |
| `POST /v1/vision/recognize` | Computer Vision | `multipart/form-data` (`image`, `topK`, `language`) → `status` (`identified` / `ambiguous` / `unknown`), `candidates`, `similar`, `category`, `reading`, `modelVersion` |
| `POST /v1/guide/ask` | Grounded RAG | `{"artifactId", "question", "language", "explanationLevel", "history"}` → `status` (`answered` / `insufficient_evidence` / `general_answer`), `answer`, verified `sources`, `modelVersion` |
| `GET /v1/catalog/search` | Search | Bilingual substring & canonical ID lookup across 11,158 unified records |
| `POST /v1/stories` | Storytelling | `{"viewedIds", "language"}` → Evidence-checked narrative across up to 6 visited artifacts with citations |
| `POST /v1/tours/recommend` | Recommendations | `{"interests", "minutes", "level", "viewedIds", "searchedIds", "language"}` → Ranked time-budgeted itinerary |
| `POST /v1/quizzes/generate` | Adaptive Learning | Generates 1–10 multiple-choice questions strictly from `viewedIds` |
| `POST /v1/quizzes/grade` | Adaptive Learning | Server-owned grading returning correctness, explanation, museum citation & adaptive difficulty adjustment |
| `POST /v1/events` | Visitor Analytics | Idempotent batch ingestion of anonymized dwell, search, recommendation & quiz interaction events |
| `GET /v1/insights` | Monitoring | Aggregated per-module latency, error rates, model versions, K-Means++ visitor segments & drift warnings |
