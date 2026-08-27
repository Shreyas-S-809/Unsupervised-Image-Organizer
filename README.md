# Unsupervised Image Organizer

**Deep Feature Embeddings, Dimensionality Reduction, Density-Based Clustering, and Interactive Folder Organization**

<p align="center">
  <img src="https://img.shields.io/badge/Deep%20Learning-TensorFlow%20%2F%20Keras-orange" alt="TensorFlow / Keras"/>
  <img src="https://img.shields.io/badge/Optional%20Encoder-CLIP%20ONNX-teal" alt="CLIP ONNX"/>
  <img src="https://img.shields.io/badge/Clustering-K--Means%20%7C%20DBSCAN%20%7C%20HDBSCAN-purple" alt="Clustering"/>
  <img src="https://img.shields.io/badge/UI-HTML%20%2F%20CSS%20%2F%20JS%20%2B%20Plotly-blue" alt="Web UI"/>
  <img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License"/>
</p>

An end-to-end unsupervised computer vision system that discovers visual structure in unlabeled image collections **without training or fine-tuning a neural network**. It pairs a frozen pretrained backbone (**MobileNetV2**, with an optional **CLIP ViT-B/32** ONNX backend) with a local Python HTTP server (`ThreadingHTTPServer`) and a vanilla HTML/CSS/JS frontend supporting three isolated workflows:

1. **Overview** — Interactive 3D t-SNE explorer, cosine nearest-neighbor lookup, and PCA-space cluster contact sheets over 1,000 precomputed CIFAR-10 images.
2. **Playground** — Single-image upload matched into the existing CIFAR-10 PCA/K-Means space (in-memory inference only).
3. **Organize Folders** — Dynamic batch clustering of any local image folder (up to 500 images / 200 MB) using HDBSCAN with conservative **Review** abstention, manual reassignment, and non-destructive ZIP export.

---

## Contents

- [Tryout (Quick Start with `sample_images/`)](#tryout-quick-start-with-sample_images)
- [UI Screenshots](#ui-screenshots)
- [System Modes & Architecture](#system-modes--architecture)
- [Engineering Design Decisions & Graphs](#engineering-design-decisions--graphs)
- [Datasets & Evaluation Results](#datasets--evaluation-results)
- [Optional: CLIP Encoder & Offline Benchmarking](#optional-clip-encoder--offline-benchmarking)
- [Docker Usage](#docker-usage)
- [Repository Structure](#repository-structure)
- [Limitations & Roadmap](#limitations--roadmap)
- [License](#license)

---

## Tryout (Quick Start with `sample_images/`)

This repository includes a ready-to-use **`sample_images/`** folder containing **37 unlabeled images** (1.67 MB total; resolutions 183–2121 px wide × 239–1193 px tall; `.jpg`/`.jpeg` files holding 27 JPEG, 9 WebP, and 1 PNG image, validated by file content rather than extension).

### 1. Clone the repository

```bash
git clone https://github.com/Shreyas-S-809/Unsupervised-Image-Organizer.git
cd Unsupervised-Image-Organizer
```

### 2. Create and activate a virtual environment (Python 3.10–3.12)

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install core dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare local model weights (one-time setup)

```bash
python app/prepare_playground.py
```

This downloads the official ImageNet MobileNetV2 weights once, rebuilds and validates the 50-D PCA projection against the saved CIFAR-10 artifacts, and writes generated files under `app/models/` (gitignored). Internet access is required only for this step; inference runs locally afterward. Both **Playground** and **Organize Folders** share these weights.

### 5. Start the web application

```bash
python app/app.py
```

Open **http://localhost:8501** in your browser. *(By default `app/app.py` binds to `127.0.0.1:8501`.)*

### 6. Test with `sample_images/`

- **Overview tab** (no setup required): Rotate/zoom the 3D t-SNE scatter plot, inspect images by ID (`0–999`), view the 6 closest cosine neighbors, browse PCA-space representative contact sheets, and toggle between **KMeans** and **DBSCAN**. *(Notice DBSCAN labels all 1,000 points as noise under the notebook parameters.)*
- **Playground tab**: Drop or select any single file from `sample_images/` (for example `sample_images/img10.jpg`) and click **Find my cluster**. The server resamples the upload in memory to match CIFAR-10's `32 × 32` distribution and returns its nearest K-Means cluster, 6 cosine-similar dataset images, and cluster representatives. Uploads are not persisted or added to the dataset.
- **Organize Folders tab**:
  1. Click **Choose folder ↗** and select the repository's **`sample_images/`** folder. *(All 37 images fit well inside the 500-image / 200 MB / 10 MB-per-file limits.)*
  2. Click **Organize images ↗**. The server decodes each image, extracts collection-specific L2-normalized MobileNetV2 embeddings (without CIFAR resizing or PCA), and runs HDBSCAN.
  3. Inspect the discovered **`Cluster_1`**, **`Cluster_2`**, … groups and the **`Review`** bucket (low-support or ambiguous images). Use any image's dropdown menu to reassign it before export.
  4. Click **Download organized ZIP ↓** to download `organized-images.zip`, containing copied files prefixed with unique numeric IDs and a `manifest.json` mapping each original path to its exported copy. Your source `sample_images/` folder is never modified.
  5. Click **Clear collection** to remove temporary server copies immediately. *(Otherwise sessions expire on cleanup after 1 hour of inactivity, with at most 3 concurrent open collections.)*

### 7. Run the test suite (optional)

```bash
python -m unittest discover -s tests -v
```

Tests cover upload validation, PCA rebuild verification (after running `prepare_playground.py`), HDBSCAN grouping and consistency checks, CLIP preprocessing, and evaluation-suite integrity.

---

## UI Screenshots

### Overview Workspace — 3D Cluster Space & Image Inspector
Interactive Plotly 3D projection of the 1,000 CIFAR-10 embeddings alongside cluster counts, image ID lookup, and the KMeans / DBSCAN strategy toggle.

![Image Organizer Overview dashboard](assets/ui-preview.png)

### Similarity Discovery & Cluster Contact Sheets
Top-6 cosine-nearest matches across the full 1280-D MobileNetV2 embedding space (right panel) and six representative images nearest each K-Means cluster mean in 50-D PCA space (bottom grid).

![Similarity discovery and cluster contact sheets](assets/discovery-preview.png)

> **Note:** Similarity scores and nearest clusters reflect visual proximity, **not** calibrated object-class confidence.

<details>
<summary>Archived Legacy Streamlit Interface (replaced by HTML/CSS/JS app)</summary>

Earlier versions of this project shipped as a Streamlit app (screenshot retained for project history). The current application runs on Python's `ThreadingHTTPServer` with local Plotly.js and does not use Streamlit Cloud.

![Legacy Streamlit UI](image.png)

</details>

---

## System Modes & Architecture

Each mode intentionally isolates its feature space so incompatible representations are never mixed:

| Mode | Input | Preprocessing | Encoder | Reduction / Grouping | Output |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Overview** | 1,000 CIFAR-10 test images (`32×32` RGB) | Bilinear resize to `224×224`, MobileNetV2 `preprocess_input` | MobileNetV2 (frozen, `pooling='avg'`, 1280-D) — *precomputed* | 50-D PCA (`random_state=42`) → 3D t-SNE (display only); K-Means (`K=10`) & DBSCAN (`eps=2.5, min_samples=10`) | 3D plot, cosine top-6 neighbors (1280-D), PCA-mean contact sheets |
| **Playground** | 1 JPEG/PNG/WebP upload (≤ 10 MB, ≤ 20 MP) | EXIF transpose, white alpha composite, **area resize to `32×32`**, bilinear `224×224` | MobileNetV2 (frozen, 1280-D) — *live CPU* | Rebuilt 50-D PCA (`projection.npz`) → nearest saved K-Means centroid | Nearest cluster ID, 6 cosine neighbors, cluster representatives (not saved) |
| **Organize Folders** | Folder (incl. nested), ≤ 500 imgs / 200 MB / 10 MB each | EXIF transpose, white alpha composite; MobileNet: `resize_with_pad(224, 224)`; CLIP: bicubic shortest-edge + center crop | **Default:** MobileNetV2 (1280-D, L2-norm)<br>**Optional:** CLIP ViT-B/32 ONNX (512-D, L2-norm) | **Per-collection HDBSCAN** (`euclidean` on L2-normed vectors, adaptive `min_cluster_size` 2–5, `min_samples=2`, strength ≥ 0.5, optional 3-NN consistency check) | Interactive groups + **Review** bucket, manual reassignment, ZIP + `manifest.json` |

### Key Implementation Details

- **No silent corruption:** Unsupported formats, empty files, corrupt payloads, and images over 10 MB / 20 MP are rejected and surfaced in the UI.
- **Session isolation:** Each Organize Folders session snapshots its active encoder and grouping config at creation (`app/organize.py`) so switching models mid-session cannot mix incompatible embeddings.
- **Non-destructive export:** Source files are read in the browser and never altered; temporary server copies live in a `TemporaryDirectory` with a 3600 s TTL (max 3 open collections).
- **Local assets:** Plotly.js is served from the installed Python package (`/plotly.min.js`), so the running web UI needs no external CDN.

---

## Engineering Design Decisions & Graphs

### Why pretrained embeddings instead of raw pixels?
Raw pixel distances break under minor translation, lighting, or framing shifts. Frozen pretrained backbones encode texture, shape, and object parts so Euclidean/cosine neighborhoods better align with visual similarity.

### Why MobileNetV2 (default) + optional CLIP ViT-B/32?
- **MobileNetV2** (`weights='imagenet'`, `include_top=False`, `pooling='avg'`, 1280-D): Lightweight CPU inference and zero extra downloads beyond the core setup.
- **CLIP ViT-B/32** (quantized ONNX, ~89.1 MB, 512-D): Optional semantic encoder for folder collections only (`app/folder_embedding.py`). Kept **inactive** by default because it did not pass the pre-registered holdout activation gates (see [Datasets & Evaluation Results](#datasets--evaluation-results)).

### PCA Explained Variance (Original Notebook Graph)
In `notebooks/02_dimnesionality_reduction.ipynb`, the 1280-D MobileNetV2 embeddings from the 1,000 CIFAR-10 images are compressed to 50 principal components before t-SNE and clustering:

![PCA Cumulative Explained Variance](image-1.png)

> **What this plot actually shows:** Although the notebook includes a `0.90` reference line, **50 principal components retain 59.4% of total variance** (component 1 alone explains 7.5%), verified directly against `app/image_features.npy`. Practically, 50-D PCA serves here as **lossy compression and denoising** to stabilize t-SNE and Euclidean distance computations — not a 90% variance-preserving transform.

### Why cluster in PCA space (and not t-SNE space)?
t-SNE preserves local neighborhood structure for 3D visualization while distorting global distances and densities. Clustering is therefore performed in 50-D PCA space (for CIFAR-10 K-Means/DBSCAN) or directly on L2-normalized embeddings (for Organize Folders HDBSCAN), never on t-SNE coordinates.

### K-Means vs. DBSCAN vs. HDBSCAN
- **K-Means (`K=10`, `random_state=42`)** — Always forces every image into 1 of 10 partitions. On the 50-D CIFAR-10 PCA embeddings, its **silhouette score is `0.0714`** (`< 0.2`), indicating weak natural separation.
- **DBSCAN (`eps=2.5, min_samples=10`)** — On the same 50-D PCA embeddings, Euclidean sparsity causes complete collapse: **1,000 / 1,000 points are labeled noise (`-1`)**.
- **HDBSCAN (Organize Folders)** — Adapts to varying density without requiring a user-supplied cluster count `K`. On L2-normalized vectors, Euclidean distance is monotonically related to cosine distance. Noise points, memberships with probability `< 0.5`, and groups shrinking below `min_cluster_size = max(2, min(5, int(sqrt(N))))` route to **Review** rather than being forced into wrong folders. Collections of 1–2 distinct images go to Review (identical embeddings form one group).

### Why Playground area-resamples uploads to `32 × 32`
The offline notebook embedded `32 × 32` CIFAR-10 images upsampled bilinearly to `224 × 224`. Passing crisp full-resolution photos directly creates a texture-distribution mismatch that collapses nearest-centroid predictions. `app/playground.py` therefore area-resamples uploads to `32 × 32` before bilinear `224 × 224` enlargement. Because the original fitted PCA object was not persisted, `prepare_playground.py` refits randomized 50-D PCA on `app/image_features.npy` and enforces strict guards before enabling uploads (`app/models/validation.json`):

| Validation Check | Measured Value | Gate |
| :--- | :---: | :---: |
| Nearest-centroid assignment agreement | `1.0` (100%) | `== 1.0` |
| Orthogonally aligned projection relative error | `7.78e-7` | `≤ 0.02` |
| MobileNetV2 embedding cosine similarity (3 saved samples) | `[1.0, 1.0, 1.0]` | `≥ 0.999` |

---

## Datasets & Evaluation Results

**Training set size:** **0 images.** No neural network is trained or fine-tuned in this repository. All image counts below are inference, exploration, or evaluation collections.

| Collection | Source | Images | Native Resolution | Model Input | Role |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **CIFAR-10 Overview** | CIFAR-10 test set (`[:1000]`) | 1,000 | `32 × 32` RGB | `224 × 224` bilinear | Precomputed PCA / t-SNE / K-Means / DBSCAN explorer |
| **Mixed-36 Regression** | CIFAR-10 subset (`test_collections/mixed_images_36.zip`) | 36 | `32 × 32` PNG | `224 × 224` padded/crop | Small-sample regression gate (4 classes × 8 + 4 outliers) |
| **Caltech-101 Suite** | Official CaltechDATA `mzrjq-6wc02` (MD5 verified) | 768 unique | Variable (`~300 × 200` typical) | `224 × 224` padded/crop | 256 dev + 256 balanced holdout + 256 fresh-subject precision holdout |
| **Bundled Tryout Folder** | `sample_images/` (tracked in repo) | 37 | `183–2121 × 239–1193` px | `224 × 224` padded | Manual testing & quick-start walkthrough |
| **User Uploads** | Local filesystem via browser | ≤ 500 / batch | Arbitrary (≤ 20 MP) | `224 × 224` padded/crop | Runtime folder organization |

### Evaluation Protocol
- Labels are used **strictly for offline scoring**, never as model inputs.
- Cluster IDs are arbitrary, so `app/benchmark_organizer.py` performs optimal **one-to-one Hungarian matching** (`scipy.optimize.linear_sum_assignment`) to prevent crediting fragmented subjects.
- Categories prefixed with `outlier_` are expected in **Review**.
- Exact pixel duplicates are blocked across splits (`app/accuracy_evaluation.py`).
- Standard ROC/AUC curves are **not applicable** to discrete unsupervised cluster partitions without calibrated per-class continuous scores.
- In `app/tune_organizer.py`, 66 configurations across MobileNet and CLIP were screened on development splits; **one** candidate was frozen in `*-selection.json` **before** evaluating holdout collections.

### Small-Sample Regression Check (`mixed_images_36`, `N = 36`)
Measured from `test_collections/benchmark-comparison.json` (default HDBSCAN settings):

| Backend | Correctly grouped | Wrongly grouped | Review (expected / unresolved) | Assigned accuracy | Success rate | Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **MobileNetV2 (active)** | 17 | 4 | 15 (3 / 12) | **81.0%** | 55.6% | 58.3% |
| CLIP ViT-B/32 (unchanged) | 19 | 8 | 9 (2 / 7) | 70.4% | 58.3% | 75.0% |

### Caltech-101 Holdout Experiments (`N = 256` per holdout, 7 October 2026)
Each 128-image collection contains 8 subjects × 15 images plus 8 singleton outliers expected in Review (`test_collections/accuracy-report.json` and `test_collections/precision-report.json`):

| Experiment | Configuration | Correctly grouped | Wrongly grouped | Review (expected / unresolved) | Assigned accuracy | Success rate | Coverage | Gate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Balanced holdout | MobileNetV2 baseline *(active)* | 232 | 2 | 22 (15 / 7) | **99.1%** | 96.5% | 91.4% | Baseline |
| Balanced holdout | CLIP (`eom, min_size=3, min_samples=3, strength=0.5`) | 239 | 4 | 13 (12 / 1) | 98.4% | 98.0% | 94.9% | Rejected *(+2 wrong)* |
| Precision / fresh subjects | MobileNetV2 baseline *(active)* | 232 | 3 | 21 (13 / 8) | 98.7% | **95.7%** | **91.8%** | Baseline |
| Precision / fresh subjects | CLIP (`eom, min_size=5, min_samples=2, strength=0.75`) | 199 | 1 | 56 (16 / 40) | **99.5%** | 84.0% | 78.1% | Rejected *(−11.7 pp success, −13.7 pp cov)* |

Pre-registered precision gates allowed at most a 5 pp drop in coverage and 2 pp drop in overall success rate (including per-collection checks). Because neither candidate passed, **MobileNetV2 remains the active default backend** (no `app/models/folder_backend.json` override is written).

---

## Optional: CLIP Encoder & Offline Benchmarking

Downloading CLIP does **not** activate it; activation requires passing disjoint benchmark gates.

```powershell
# 1. Install ONNX Runtime (keeps requirements.txt unchanged)
.\venv\Scripts\python.exe -m pip install -r requirements-organize.txt

# 2. Download ~89 MB quantized CLIP ViT-B/32 ONNX model & verify SHA-256
.\venv\Scripts\python.exe app/prepare_organizer.py

# 3. Compare MobileNet vs CLIP on a labeled regression + holdout CSV (filename,visual_category)
.\venv\Scripts\python.exe app/benchmark_organizer.py `
  --folder test_collections/mixed_images_36 `
  --labels test_collections/mixed_images_36_answer_key.csv `
  --holdout-folder "D:\path\to\independent-images" `
  --holdout-labels "D:\path\to\labels.csv" `
  --output test_collections/benchmark-comparison.json
```

To reproduce the Caltech-101 tuning pipeline, save **caltech-101.zip** (~137 MB) from the [official CaltechDATA record](https://data.caltech.edu/records/mzrjq-6wc02) to `test_collections/caltech-101.zip`, then run:

```powershell
.\venv\Scripts\python.exe app/prepare_accuracy_data.py
.\venv\Scripts\python.exe app/tune_organizer.py --activate
```

Fresh-subject precision experiment:
```powershell
.\venv\Scripts\python.exe app/prepare_accuracy_data.py --fresh-holdout-from test_collections/caltech_accuracy --output test_collections/caltech_precision
.\venv\Scripts\python.exe app/tune_organizer.py --suite test_collections/caltech_precision/suite.json --output test_collections/precision-report.json --objective precision --activate
```

To force MobileNet back at any time, write `{"backend": "mobilenet"}` to `app/models/folder_backend.json` and restart the server. Note that `test_collections/` is gitignored and not required to run the web app.

---

## Docker Usage

Run `python app/prepare_playground.py` locally first (so `app/models/` exists when copied), or mount `app/models/` at runtime:

```bash
docker build -t image-organizer .
docker run --rm -p 8501:8501 image-organizer
```

If generating models inside the container:
```powershell
docker run --rm -v "${PWD}/app/models:/app/app/models" image-organizer python app/prepare_playground.py
docker run --rm -p 8501:8501 -v "${PWD}/app/models:/app/app/models" image-organizer
```

Open **http://localhost:8501**. *(On Windows, browsers cannot navigate directly to `0.0.0.0:8501` printed by the container.)*

---

## Repository Structure

```text
Unsupervised-Image-Organizer/
├── app/
│   ├── app.py                        # ThreadingHTTPServer, API routes, static serving
│   ├── playground.py                 # Single-image inference & validated PCA rebuild
│   ├── prepare_playground.py         # One-time MobileNetV2 download & PCA check CLI
│   ├── organize.py                   # Session lifecycle, batch extraction, ZIP export
│   ├── folder_embedding.py           # Optional quantized CLIP ViT-B/32 ONNX backend
│   ├── folder_grouping.py            # HDBSCAN grouping & optional 3-NN consistency check
│   ├── prepare_organizer.py          # One-time CLIP download & SHA-256 verification
│   ├── benchmark_organizer.py        # Hungarian matching scorer & gated activation
│   ├── accuracy_evaluation.py        # Suite loader, pixel-dup guard, embedding cache
│   ├── prepare_accuracy_data.py      # Caltech-101 dev/holdout suite builder
│   ├── tune_organizer.py             # 66-config dev selector + frozen holdout eval
│   ├── image_features.npy            # Saved 1000 × 1280 MobileNetV2 embeddings
│   ├── pca_features.npy              # Saved 1000 × 50 PCA projections
│   ├── tsne_3d.npy                   # Saved 1000 × 3 t-SNE coordinates
│   └── static/                       # index.html, styles.css, app.js, organize.{css,js}
├── assets/
│   ├── ui-preview.png                # Overview dashboard screenshot
│   └── discovery-preview.png         # Similar images & contact sheets screenshot
├── notebooks/
│   ├── 01_feature_extraction.ipynb
│   ├── 02_dimnesionality_reduction.ipynb
│   └── 03_clustering.ipynb
├── sample_images/                    # 37 unlabeled images for quick Tryout
├── tests/                            # Unit tests (playground, organize, CLIP, accuracy)
├── image_data.npy                    # 1000 × 32 × 32 × 3 CIFAR-10 image array
├── viz_data.csv                      # t-SNE coords + K-Means / DBSCAN cluster IDs
├── image-1.png                       # Original PCA cumulative variance plot (from nb02)
├── image.png                         # Archived legacy Streamlit UI screenshot
├── main.tex / report.tex             # Overleaf-ready 10-slide LaTeX Beamer presentation
├── TECHNICAL REVIEW.pdf              # Compiled project review slides
├── requirements.txt                  # Core runtime dependencies
├── requirements-organize.txt         # Optional CLIP ONNX Runtime dependency
├── Dockerfile
└── LICENSE
```

*(Generated model files under `app/models/` and offline evaluation artifacts under `test_collections/` are ignored by Git.)*

---

## Limitations & Roadmap

### Current Limitations
- **Low-resolution CIFAR-10 ceiling:** `32 × 32` thumbnails lose fine texture detail; 50-D PCA explains only 59.4% of variance, K-Means silhouette is `0.0714`, and DBSCAN yields 100% noise.
- **Collection-dependent density:** HDBSCAN needs visual repetition to form clusters. Highly diverse small folders push many valid images into **Review**. Membership probabilities and consistency margins are heuristics, not calibrated semantic probabilities.
- **Benchmark domain scope:** High Caltech-101 holdout numbers reflect curated object categories and do not guarantee equivalent accuracy on unconstrained personal photography.
- **CLIP preprocessing bias:** Center cropping discards peripheral subjects near image edges.
- **Ephemeral session storage:** Open folder sessions live in memory (max 3, 1-hour TTL) and are lost when the server restarts.
- **Legacy hosting:** Any prior Streamlit Cloud link serves only the archived Streamlit version, not this HTML/CSS/JS workspace.

### Potential Next Improvements
- Evaluate self-supervised backbones (e.g., DINOv2) that preserve fine-grained patch semantics across varying resolutions.
- Add human-in-the-loop constraint feedback (must-link / cannot-link) driven by manual reassignments in the **Review** panel.
- Add UMAP as a faster alternative to t-SNE for larger collections.
- Persist Organize Folders sessions and support optional cluster search/filtering in Overview.

---

## License

MIT License — see [LICENSE](LICENSE) for details.
