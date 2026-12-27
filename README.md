# Bina.az · Property price prediction

Can a model estimate a property’s asking price? How well can it tell whether a listing is priced above the median? We studied both questions using **64,454 distinct listings** from Bina.az. The dataset contains advertised prices only.

[Read the report](report/report.pdf) · [View the slides](presentation/slides.pdf) · [Run the project](START.md)

## Two prediction tasks

| Task | Target | Implementation |
| --- | --- | --- |
| Regression | Asking price in AZN | NumPy decision tree fitted to size-adjusted log prices |
| Classification | Whether the price exceeds the training median | NumPy classification tree and a mini-batch Pegasos SVM with linear and random Fourier features |

We evaluated the custom models against scikit-learn baselines on the same splits. The [report](report/report.pdf) compares prediction errors, classification performance and training time.

## How the experiment works

1. **Clean the listings.** We kept one observation per listing URL, standardized area units and split floor descriptions into numeric features.
2. **Separate training from evaluation.** The training set determines the imputation values, clipping bounds and price threshold. For this split, a listing at exactly 210,000 AZN belongs to the standard tier. Only prices above that threshold count as premium.
3. **Measure the effect of outliers.** The regression experiment uses a training-only check for unusual prices per square metre within each property type. All 9,669 test listings remain in the main evaluation.

## Run locally

Use Python 3.11 or 3.12 in a virtual environment. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m src.run_all --check
```

The checks run without the dataset. For the full experiment, download the [Bina.az sale dataset](https://www.kaggle.com/datasets/sehriyarmemmedli/binaaz-sale-project) and save the extracted CSV as `data/bina_az_sale.csv`.

```bash
python -m src.run_all
```

Figures appear in `report/figures/` and machine-readable results in `report/figures/results/`. Use `--quick` for a smaller test run. See the [setup guide](START.md) for Windows commands and custom file paths.

## Team

Developed at AI Academy for the Machine Learning course.

| Contributor | Work |
| --- | --- |
| [Yaqub Xəlilli](https://github.com/yagubbx) | [Data preparation](src/data_prep.py), [experiment orchestration](src/run_all.py), baseline comparisons and report |
| [Elmir Əsgərov](https://github.com/elmiresgerov) | [Pegasos SVM](src/svm.py), setup guide and presentation |
| [Ruslan Sadiqov](https://github.com/ruslansadiqov) | [Decision tree](src/decision_tree.py), [evaluation metrics](src/evaluate.py) and contribution report |

[Team contributions](contribution_report.md) · [Original course brief](COURSE_BRIEF.md)
