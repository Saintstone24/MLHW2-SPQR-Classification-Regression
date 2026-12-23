# Image Classification & Regression on the SPQR RoboCup Dataset

Homework 2 for the *Machine Learning* course (MSc in Artificial Intelligence and Robotics, Sapienza University of Rome, a.y. 2025/26).

![Match animation](report/images/matchup.gif)

The project tackles two vision tasks on images captured by the cameras of RoboCup robots (SPQR team):

1. **Classification**: classify each annotated object into one of five classes: `robot`, `ball`, `goalspot`, `goalpost`, `centerspot`.
2. **Regression**: given an image and a class, predict the center of one bounding box of that class.

The full write-up is in [`report.pdf`](report.pdf).

## Highlights

- **Custom PyTorch datasets** for both tasks ([`src/Datasets`](src/Datasets)). Includes a dataset analysis that found ~33% of the annotated files missing from the images directory.
- **Transfer learning + hyperparameter search with Ray Tune** over AlexNet, ResNet18, DenseNet121, EfficientNetV2, and MobileNetV3. The search covers learning rate, class weighting, and augmentation, with ASHA early stopping. Every run is driven by a single JSON config ([`src/ClassificationTuning`](src/ClassificationTuning)).
- **From-scratch retraining** of the best architectures, plus **saliency-map** analysis for interpretability.
- **Custom CNN regressors** for center prediction: a single "monolith" model and a smaller per-class ensemble, both tuned with Ray Tune ([`src/Regression`](src/Regression)).

## Repository structure

```
├── report.pdf           # Final report
├── report/
│   ├── source/          # Org/LaTeX source of the report
│   └── images/          # Figures used in the report
├── src/
│   ├── Datasets/        # PyTorch Dataset classes + dataset statistics
│   ├── AlexNet/         # First AlexNet experiments (plain training and Ray Tune)
│   ├── ClassificationTuning/  # Generic Ray Tune pipeline (raytuner.py), configs and results per model
│   ├── Regression/      # Regression models, tuning, testing and analysis (+ "_s" small-ensemble variant)
│   ├── Utils/           # Data loading, logging and plotting helpers
│   ├── visualizations/  # Image grids and saliency maps
│   └── local_paths.example.py  # Template for machine-specific paths
├── utils/
│   ├── download-models.py    # Downloads pretrained torchvision weights for offline use
│   ├── print_dataset_info.py # Dataset sanity checks (missing files, class distribution)
│   └── test-model.py
├── requirements.txt
└── setup.py
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                # makes the `src` package importable
```

### Dataset

The dataset is **not** included in this repository. Place it in the repository root like this:

```
spqr_dataset/
├── images/                         # *.jpg frames from the upper/lower cameras
└── raw/
    └── corrected_bbx_annotations.csv
```

### Local paths

Dataset and Ray Tune result locations are read from `src/local_paths.py`, which is not versioned. Create it from the template:

```bash
cp src/local_paths.example.py src/local_paths.py
```

The defaults point to `spqr_dataset/` and `ray_results/` in the repository root. Edit them if your data lives elsewhere.

### Pretrained weights

Pretrained backbones are cached locally and are not versioned. Download them with:

```bash
cd utils && python download-models.py   # saves to utils/my_offline_models/
```

## Running

```bash
# Classification: hyperparameter search driven by rayconfig.json
cd src/ClassificationTuning
python raytuner.py
python hyperparam-analysis.py      # plots for the chosen experiment

# Regression
cd src/Regression
python regression_tuning.py        # or regression_tuning_s.py for the small ensemble
python regression_model_tester.py
python regression_hyperparam_analysis.py
```

Plots, classification reports, and confusion matrices are saved next to each script, in per-model or per-run folders.

