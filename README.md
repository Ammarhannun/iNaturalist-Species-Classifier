# iNaturalist species classifier

[Project walkthrough and demo video](https://ammarhannun.github.io/projects/inaturalist.html#demo) · [Portfolio](https://ammarhannun.github.io/)

Telling **500 plant, animal and fungus species** apart from a single photo, with only
**40 training photos per species**, on a seeded subset of iNaturalist 2021.

This repo holds my part of the project: the data pipeline, a complete classical computer
vision system, and the final evaluation that every model (classical and deep) was scored through.

![The four hand-crafted descriptors on one photo](docs/descriptors.jpg)

## Results on 5,000 held-out test photos

| Model | Test top-1 | Train time |
|---|---|---|
| Classical: colour histogram + Random Forest (this repo) | 9.6% (top-5 23.1%) | under a minute |
| CNN trained from scratch | 59.2% | 4.6 h |
| EfficientNet-B0, ImageNet pretrained | 74.3% | 0.9 h |
| ConvNeXt-Tiny, ImageNet pretrained | 80.5% | 1.6 h |
| ConvNeXt-Small, ImageNet pretrained | **83.4%** (top-5 94.4%) | 2.5 h |

All five were trained on the same manifest and scored once by `03_final_evaluation.ipynb`.
The deep models' training notebooks are not in this repo.

## What's here

| Notebook | What it does |
|---|---|
| `00_download_subset.ipynb` | Samples 500 species (seed 9517) from the iNat2021 archives, pulls only those ~30k photos, resizes them and writes the shared manifest. |
| `01_traditional_pipeline.ipynb` | Four descriptors (HSV colour histogram, LBP texture, HOG, 300-word dense-SIFT bag of visual words with RootSIFT), each with a linear SVM or Random Forest. Picks the winner on validation only, then fits and saves it. |
| `03_final_evaluation.ipynb` | The only code that opens the test set. Top-1/top-5, balanced accuracy, macro P/R/F1, confusion matrices, which species get confused and whether they're related, per-species performance, real success and failure photos, and accuracy against compute. |

`results/classical_validation_grid.csv` has the validation accuracy of every descriptor and classifier pairing:

![Validation accuracy for each descriptor and classifier](docs/ablation.jpg)

## Data

| | |
|---|---|
| Source | iNaturalist 2021 `train_mini` and `val` ([download](https://github.com/visipedia/inat_comp/tree/master/2021)) |
| Species | 500, sampled with seed 9517 |
| Train / validation / test | 40 / 10 / 10 photos per species (20,000 / 5,000 / 5,000) |

The official iNat2021 test labels were never released, so the official validation images
are the held-out test set.

## Running it

1. Run `00_download_subset.ipynb` once. It builds the subset and the manifest.
2. Run `01_traditional_pipeline.ipynb` (CPU, about 30 to 45 minutes, mostly feature extraction).
   It has a `QUICK_MODE` flag for a two-minute smoke test.
3. Run `03_final_evaluation.ipynb` last, once. It scores any CNN checkpoints it finds next to the
   classical model.

Each notebook finds the data automatically (current directory, `/content/comp9517`, or Google
Drive). Add your own path to `CANDIDATE_ROOTS` if it lives elsewhere.

## Doing it properly

- **No leakage.** Train, validation and test paths are asserted disjoint at the top of every
  notebook. The SIFT vocabulary, scaler and PCA are fitted on training data only.
- **Selection on validation only.** Every descriptor, classifier and hyperparameter choice uses
  the validation split. The test split is read once.
- **Reproducible.** Seed 9517 for the class sample, NumPy, the k-means codebook and shuffling.

## Built with

Python · OpenCV (SIFT) · scikit-image (HOG, LBP) · scikit-learn (MiniBatchKMeans, LinearSVC,
RandomForest, PCA, Nyström) · NumPy · pandas · matplotlib · PyTorch (for scoring the CNNs)
