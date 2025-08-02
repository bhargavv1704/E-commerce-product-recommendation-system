# E-Commerce Product Recommendation System

An end-to-end recommender pipeline that delivers personalised product suggestions for an online retail platform.  
The project combines **collaborative filtering**, **content-based ranking**, and a simple **hybrid ensemble** to maximise relevance while remaining lightweight enough for near-real-time inference.

---

## Table of Contents

1. [Project Overview](#project-overview)  
2. [Dataset](#dataset)  
3. [Quick Start](#quick-start)  
4. [Modeling Approach](#modeling-approach)  
5. [Reproducing the Results](#reproducing-the-results)  

---

## Project Overview

Modern e-commerce sites thrive on relevant product recommendations. This repo demonstrates a **from-scratch implementation** that:

- Explores and cleans user–item interaction data.  
- Builds baseline popularity and neighbourhood models.  
- Engineers text & image features for content similarity.  
- Trains matrix-factorisation (ALS) and ANN models.  
- Blends scores via a weighted hybrid to improve recall.  
- Packages the logic behind a single `/recommend/<user_id>` API.  

---

## Dataset

The primary interactions data comes from the public **Amazon Ratings** dataset on Kaggle:  
<https://www.kaggle.com/datasets/skillsmuggler/amazon-ratings>

> **Tip 🗂️** Large raw files are managed with [Git LFS](https://git-lfs.github.com/).

---

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/<your-handle>/ecommerce-recsys.git
cd ecommerce-recsys

# 2. Create an isolated environment
python -m venv venv && source venv/bin/activate

# 3. Install requirements
pip install -r requirements.txt

# 4. Run the data pipeline (may take a while)
python src/data/make_dataset.py --input data/raw --output data/processed

# 5. Train & evaluate models
python src/models/train.py --config configs/base.yaml
python src/models/evaluate.py --config configs/base.yaml

# 6. Launch the demo API
uvicorn app.main:app --reload

```

## Modeling Approach

1. **Baseline Popularity** – global top-N lists and category-aware priors.  
2. **Item-based k-NN** – cosine similarity on the implicit user–item matrix.  
3. **Matrix Factorisation (ALS)** – optimised with implicit confidence weights.  
4. **Content-Based** – TF-IDF / fastText embeddings on titles & descriptions; optional CLIP vectors for images.  
5. **Hybrid Blending** – simple linear combination tuned on validation MAP.

Full experimentation details live in `notebooks/modeling.ipynb` and the accompanying PDF report.

---

## Reproducing the Results

1. Download the Kaggle notebook (`*.ipynb`) and place it under `notebooks/`.  
2. (Optional) Convert it to a plain script:

   ```bash
   jupyter nbconvert --to script notebooks/ecommerce-recommendation.ipynb
