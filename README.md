# 🧠 The Unsupervised Image Organizer

**Visualizing High-Dimensional Image Clusters using CNN Embeddings, PCA & t-SNE**

<p align="center">
  <img src="https://img.shields.io/badge/Deep%20Learning-TensorFlow-orange"/>
  <img src="https://img.shields.io/badge/Clustering-Unsupervised-purple"/>
  <img src="https://img.shields.io/badge/Visualization-3D%20Interactive-blue"/>
  <img src="https://img.shields.io/badge/UI-HTML%20%2F%20CSS%20%2F%20JS-black"/>
</p>

> **Goal:**  
> Take a messy pile of unlabeled images and automatically organize them into meaningful visual groups — without using a single label — and explore those groups interactively in 3D.

Here I Have Used CIFAR-10 Dataset, it has 10000 images, but i have considered only first 1000 images,  
**Link 👉**
[Click Here](https://www.kaggle.com/c/cifar-10)

This project demonstrates how **semantic structure can emerge from data alone** by combining deep feature extraction, dimensionality reduction, and unsupervised clustering, packaged as a fast, interactive system.

---

## 🚀 Why This Project Matters


**Insted of Doing Clustering Tabular Data, Static 2D Plots, We can be**
- Working with a **unstructured image data**
- Using a **pre-trained CNN as a feature extractor**
- Separating **modeling**, **visualization**, and **deployment**
- Building an **interactive system**

The result feels closer to a lightweight, unsupervised version of *Google Photos clustering* — but built from first principles.

---

## 🧩 High-Level Pipeline


```
Raw Images
      ↓
CNN Feature Extraction (MobileNetV2)
      ↓
1280-D Semantic Embeddings
      ↓
PCA (Noise Filtering & Compression)
      ↓
t-SNE (3D Visualization Space)
      ↓
Unsupervised Clustering (K-Means / DBSCAN)
      ↓
Interactive 3D Exploration (HTML, CSS, JavaScript + Plotly)
```

Each stage is intentionally isolated so the system is:
- **Debuggable**
- **Reproducible**
- **Fast at runtime**

---

## 📁 Repository Structure

```
unsupervised-image-organizer/
│
├── app/
│   ├── app.py                  # Python artifact server
│   ├── static/                # HTML, CSS and JavaScript interface
│   ├── pca_features.npy        # PCA-compressed embeddings
│   ├── tsne_3d.npy             # 3D visualization coordinates
│   └── image_features.npy      # CNN embeddings
│
├── notebooks/
│   ├── 01_feature_extraction.ipynb
│   ├── 02_dimensionality_reduction.ipynb
│   └── 03_clustering.ipynb
│
├── assets/
│   └── pipeline_diagram.png
│
├── image_data.npy             # Raw images (runtime artifact)
├── viz_data.csv                # Final visualization + cluster metadata
├── requirements.txt
├── README.md
└── LICENSE
```

**Design choice:** Heavy computation happens once in notebooks. The Python server only loads artifacts → no recomputation, fast UX.

***This project is fully containerized, please refer to the Docker commands below.***
---

## 🧠 Key Design Decisions (Engineering Rationale)

### 🔹 Why not cluster raw pixels?

Pixel distances are extremely fragile — a 1-pixel shift completely changes the math.

**Fix:** Use a pre-trained CNN to extract semantic embeddings that encode:
- Texture
- Shape
- Object parts
- Visual context

### 🔹 Why MobileNetV2?

- Lightweight and fast
- Pre-trained on ImageNet
- Excellent trade-off between speed and semantic quality
- Ideal for feature extraction, not classification

### 🔹 Why PCA before t-SNE?

- t-SNE is slow and unstable in very high dimensions
- PCA removes noise and compresses global structure
- PCA acts as a semantic filter, not just a math trick

**PCA is used here as meaning compression, not visualization.**

### 🔹 Why not cluster on t-SNE output?

t-SNE distorts global distances and is not mathematically suitable for clustering.

**Correct approach:**
- Cluster in PCA space
- Visualize in t-SNE space

![alt text](image-1.png)



---

## 🔍 Clustering Strategy

### K-Means
- Forces a fixed number of clusters
- Useful for testing whether embeddings naturally separate into groups
- Provides stable, interpretable partitions


### DBSCAN
- Density-based clustering
- No need to specify number of clusters
- Naturally detects outliers and ambiguous images

**Using both highlights the difference between:**
- *Forcing structure* vs *discovering structure*

---

## 🖥️ Interactive Application

![Image Organizer dashboard](assets/ui-preview.png)

The responsive, Vercel-inspired dark interface provides:

- 3D interactive visualization (Plotly)
- Color-coded clusters
- Manual image lookup via ID
- Toggle between clustering strategies
- Click a point to inspect its image, or use the image ID controls
- Reset the 3D camera view
- Find six similar images using cosine similarity of the saved CNN embeddings (excluding the selected image)
- Browse six representatives nearest each cluster mean in PCA space; click any thumbnail to inspect it

Similarity is not classification confidence. DBSCAN noise is excluded from contact sheets; the current saved DBSCAN results contain only noise. Discovery results are computed once per server process and cached. No model retraining or extra dependencies are needed.

### Playground tab

Upload a JPEG, PNG or WebP (up to 10 MB / 20 megapixels), then choose **Find my cluster**. The result shows the nearest KMeans cluster, six cosine-similar dataset images, and representatives from that cluster. Uploads and results remain in Playground; Overview keeps its existing controls and dataset.

The server decodes uploads in memory, applies EXIF orientation, composites transparency on white, and uses RGB pixels, area resampling to the dataset’s 32 × 32 resolution, TensorFlow bilinear enlargement to 224 × 224, MobileNetV2 `preprocess_input`, and average-pooled ImageNet features, matching the extraction notebook. Uploaded files are not saved or added to the collection. The nearest cluster is a visual grouping, not an object label or calibrated confidence. DBSCAN and t-SNE are not used for upload prediction.

The original fitted PCA was not saved. Setup rebuilds its 50-dimensional randomized PCA from the existing CNN features and derives centroids using the saved KMeans memberships. It refuses to enable uploads unless all existing nearest-center assignments are preserved and the aligned projection differs by no more than 2%. It also checks MobileNetV2 embeddings against three saved examples. `app/models/validation.json` records the checks. Original artifacts and cluster IDs are never overwritten. Rerun setup and restart after changing the dataset. Generated models are ignored by Git; each new checkout needs setup.

For Docker, prepare locally before building (the generated models are copied), or run `docker run --rm -v "${PWD}/app/models:/app/app/models" image-organizer python app/prepare_playground.py` and mount that same directory when starting the container.

Run upload validation and, after setup, real-model checks:
```bash
python -m unittest discover -s tests -v
```

This turns abstract embeddings into human-interpretable insight.

---

## ⚙️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Deep Learning | TensorFlow / Keras |
| Feature Extraction | MobileNetV2 (pre-trained) |
| Dimensionality Reduction | PCA, t-SNE |
| Clustering | K-Means, DBSCAN |
| Data Processing | NumPy, Pandas |
| Visualization | Plotly (3D interactive) |
| Interface | HTML, CSS, vanilla JavaScript |
| Server | Python HTTP server (local / Docker) |

---

## ▶️ Running the App Locally


1. **Clone the repository**
   ```bash
   git clone https://github.com/Shreyas-S-809/Unsupervised-Image-Organizer
   cd Unsupervised-Image-Organizer
   ```

2. **Initialize and Activate Virtual Environment**
   ```powershell
   # Create environment
   python -m venv en

   # Activate (Windows)
   en\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare Playground once** (Python 3.10–3.12)
   ```bash
   python app/prepare_playground.py
   ```
   This downloads official ImageNet MobileNetV2 weights and writes upload-only models to `app/models/`. It requires internet access once; uploads run locally afterward.

5. **Run the Application**
   ```bash
   python app/app.py
   ```

Open http://localhost:8501. All heavy ML computation is already done; the interface uses the existing artifacts. Plotly is served locally, so no external CDN is needed.

The HTML, CSS and JavaScript live in `app/static/`. Python serves the saved data and image previews; the notebooks and ML pipeline are unchanged.

6. **OR Run it using Docker**

First, build the updated image:

   ```bash
   docker build -t image-organizer .
   ```
Next, Start the container. Make sure to map the ports correctly to `8501`

  ```bash
  docker run --rm -p 8501:8501 image-organizer
  ```
Once the container is running, open your web browser and navigate to:
  http://localhost:8501

> _(Note: The terminal might output a link to `0.0.0.0.:8501`. If you are windows, Browsers cannot route to `0.0.0.0`, so always use `localhost` instead!)._
---

## 🚀 Deployment

The HTML/CSS/JavaScript version runs locally or in the Docker container above. The previous Streamlit Cloud deployment does not serve this new interface.

All computationally heavy steps (CNN feature extraction, PCA, t-SNE, clustering) remain offline in the notebooks. The server reads the existing `.npy` and `.csv` artifacts without recomputing or changing them.

---

## 📌 Possible Extensions

- Swap CIFAR-10 for a custom image dataset
- Add cluster filtering & search
- Introduce a feedback loop for human-in-the-loop refinement
- Replace t-SNE with UMAP for faster scaling
- Deploy with Docker / Hugging Face Spaces

---

## 🏁 Final Note

This project was intentionally designed to show that:

> **Unsupervised learning is not about accuracy — it is about structure, assumptions, and interpretation.**

---

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

**Built with 🧠 and ☕**
**Thank You! 🙌**


## Organize Folders

The **Organize Folders** tab accepts a folder (including nested folders) of JPEG, PNG and WebP images. Limits: 500 images, 10 MB per file, 200 MB total. Unsupported or corrupt images are reported rather than silently included.

1. Choose a folder. No group count or tuning controls are required.
2. Choose **Organize images** and review the grouped thumbnails.
3. Change individual assignments with their menus; **Review** keeps uncertain images separate.
4. Download the ZIP and extract it to obtain `Cluster_1`, `Cluster_2`, etc. Source files are never moved, deleted or overwritten. Unique numeric filename prefixes prevent collisions; `manifest.json` maps original paths to exported copies.

This feature reuses the local MobileNetV2 weights but creates a separate collection-specific feature space: full-resolution RGB images are aspect-preservingly resized/padded to 224 × 224, preprocessed and embedded, then L2-normalized. HDBSCAN discovers density-supported groups from the complete uploaded collection, without CIFAR centroids, its 32 × 32 preprocessing, or its PCA. There is no fixed number of output clusters and no manual count selector. Internally the minimum group size scales from 2 to 5 with collection size, with `min_samples=2`. Noise and membership strengths below 0.5 go to **Review**; groups that become too small after that filtering also go to Review. These are conservative heuristics, not calibrated semantic confidence. One image or two distinct images go to Review; identical embeddings can form a group. If no supported groups emerge, the whole collection remains exportable in Review. Original cluster numbers are remapped only for readable folder names. The existing Overview and Playground pipelines are unchanged.

MobileNet remains the default until a candidate passes the comparison below. Review groups before exporting. Its existing setup needs no additional downloads. An optional CPU-only CLIP ViT-B/32 encoder is now available for folder collections; it does not change Overview or Playground. Each collection keeps the encoder it started with, so model changes cannot mix incompatible embeddings.

### Compare the semantic encoder

Run these commands from the project root, using the project virtual environment:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-organize.txt
.\venv\Scripts\python.exe app/prepare_organizer.py
.\venv\Scripts\python.exe app/benchmark_organizer.py --folder test_collections/mixed_images_36 --labels test_collections/mixed_images_36_answer_key.csv --output test_collections/benchmark-comparison.json
```

Setup downloads approximately 89 MB once, verifies the model SHA-256, and checks its runtime. Uploaded images are processed locally; no image bytes go to the model provider. Downloading alone does **not** activate CLIP. The encoder uses the model's published RGB, bicubic shortest-edge resize, center-crop, and normalization recipe. This crop may discard subjects at image edges. Model source: [Xenova's CLIP ONNX export](https://huggingface.co/Xenova/clip-vit-base-patch32); [processor configuration](https://huggingface.co/Xenova/clip-vit-base-patch32/blob/main/preprocessor_config.json).

The benchmark embeds each image with each model and runs the same automatic HDBSCAN grouping. Labels are used **only to score the output**, never as model inputs. Reports distinguish incorrect assignments, unresolved images, appropriate Review placements, coverage, and assigned accuracy. One-to-one cluster/category matching prevents giving full credit to a subject fragmented across many folders. Categories prefixed `outlier_` are expected in Review. Other categories should have multiple examples. The original 36-image test scores 20/36 successful placements (55.6%) and 17/21 correctly assigned images (81.0%); these are small-sample measurements, not general accuracy.

To evaluate an independent folder, create a CSV with `filename,visual_category` columns. Filenames are relative to that folder. Include multiple examples of each subject and optional outliers; prefer original full-resolution photos. The generated test collection is a local artifact, not a required application dependency.

```powershell
.\venv\Scripts\python.exe app/benchmark_organizer.py --folder test_collections/mixed_images_36 --labels test_collections/mixed_images_36_answer_key.csv --holdout-folder "D:\path\to\independent-images" --holdout-labels "D:\path\to\labels.csv" --output test_collections/benchmark-comparison.json --activate
```

Activation requires higher successful-placement rates on **both** collections, no lower assigned accuracy, and no increase in wrong assignments. Identical image contents shared between the two collections are rejected. Missing dependencies or failed comparisons leave the active model unchanged and are recorded as errors, not silently counted as passes. Passing this gate is useful evidence, not a generalization guarantee. Restart the server and select the collection again after activation. To return to MobileNet, set `app/models/folder_backend.json` to `{"backend": "mobilenet"}` and restart.

CLIP installation and real inference have now been verified locally. On the original 36-image regression sample, unchanged CLIP grouping scored 58.3% successful placements but only 70.4% assigned accuracy, versus MobileNet's 55.6% and 81.0%. That is not a reliable upgrade; MobileNet remains active until an evaluated configuration passes the gates below.

### Improve grouping using development and holdout collections

The new `folder_grouping.py` keeps the current defaults and supports candidate changes for finer HDBSCAN leaf groups, minimum support, membership strength, and an optional consistency check. That check requires agreement from at least two of the three nearest images and a similarity advantage over competing groups. It only rejects questionable members; it never forces Review images into a folder. These scores are heuristics, not semantic probabilities. Each open collection snapshots both its encoder and grouping settings.

1. Download **caltech-101.zip** (approximately 137 MB) from the [official CaltechDATA record](https://data.caltech.edu/records/mzrjq-6wc02), and save it to `test_collections/caltech-101.zip`. No manual extraction or labeling is necessary.
2. Run the following from the project root:

```powershell
.\venv\Scripts\python.exe app/prepare_accuracy_data.py
.\venv\Scripts\python.exe app/tune_organizer.py --activate
```

The preparation script verifies the published archive checksum, reads only selected images without extracting archive paths, and creates **512 images** across four collections: two for development and two for holdout. Each collection has eight subjects with 15 images each plus eight singleton subjects expected in Review. It uses source labels for evaluation only. Files have neutral names; label CSVs stay outside image folders. Exact pixel duplicates are removed before splitting. The test collections contain different images from the same dataset, not evidence of performance across all photography domains.

The tuner compares 66 configurations across MobileNet and CLIP on the development collections. It freezes one choice in `accuracy-report-selection.json` **before** evaluating that choice on holdout. It does not use holdout scores to choose an alternative. Activation requires better overall success and assigned accuracy, no reduction in coverage, and no increase in wrong assignments, with no regression on individual collections. A failed comparison leaves the app's model/configuration unchanged. The 90% assigned-accuracy target is not a guarantee or a reported result.

`test_collections/accuracy-report.json` contains measured counts, coverage, settings, and per-image assignments. Extracted embeddings are cached under `test_collections/embedding_cache`; content, model weights and preprocessing code determine cache keys. The suite loader rejects pixel duplicates across collections. Keep the holdout set untouched while developing; repeated tuning against its results turns it into development data. Existing reports are not overwritten automatically.

Exploratory tuning on the old 36-image sample reached 63.9% successful placements but 79.2% assigned accuracy. Those are development results, not independent accuracy, and they do **not** justify activation over the 81.0% baseline. The larger comparisons have now completed; neither candidate met its activation criteria. No UI changes were made.

### Measured results (7 October 2026)

The supplied official archive was verified. In total, 768 unique images were used: 256 for development, 256 for the initial holdout, and 256 fresh holdout images from different subjects for a precision-focused experiment. Each candidate was selected using development results only. Neither model was retrained.

| Experiment (256 holdout images each) | Configuration | Correctly grouped | Wrongly grouped | Review | Assigned accuracy | Overall successful placements |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| First, balanced | Existing MobileNet | 232 | 2 | 22 | 99.1% | 96.5% |
| First, balanced | Selected CLIP candidate | 239 | 4 | 13 | 98.4% | 98.0% |
| Second, precision / fresh subjects | Existing MobileNet | 232 | 3 | 21 | 98.7% | 95.7% |
| Second, precision / fresh subjects | Selected CLIP candidate | 199 | 1 | 56 | 99.5% | 84.0% |

The first candidate increased mistakes. The second reduced mistakes but required much more Review. **The user chose to keep the existing MobileNet configuration.** The higher-precision candidate is not active. These dataset-specific measurements do not establish general accuracy for personal photos. On the original 36 tiny images, the precision candidate still produced 8 wrong assignments and 70.4% assigned accuracy.

For reproducibility, the second experiment used:

```powershell
.\venv\Scripts\python.exe app/prepare_accuracy_data.py --fresh-holdout-from test_collections/caltech_accuracy --output test_collections/caltech_precision
.\venv\Scripts\python.exe app/tune_organizer.py --suite test_collections/caltech_precision/suite.json --output test_collections/precision-report.json --objective precision --activate
```

Before testing, the precision objective was defined as higher assigned accuracy and fewer mistakes, with at most 5 percentage points less coverage and at most 2 points less overall successful placement, including checks per collection. Its candidate exceeded those limits, so activation was rejected. The datasets and reports already exist locally; those commands refuse to overwrite existing outputs. Do not repeatedly select against inspected holdout results and call that independent validation.

Reports are saved in `test_collections/accuracy-report.json`, `test_collections/precision-report.json`, and the readable `test_collections/accuracy-summary.md`. No additional downloads are needed to inspect these results.

The browser sends selected image bytes to the app server. Temporary server copies are removed by **Clear collection**, normal server shutdown, or cleanup when a new collection is created after an hour of inactivity. At most three collections are held at once. Restarting the server loses open collections. The app exports a ZIP rather than writing into the original folder through the browser.
