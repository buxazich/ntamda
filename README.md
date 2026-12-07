# Reproducing ODTE on 49 datasets

This project reproduces four configurations from Montañana, Gámez, and Puerta (2025): Random Forest, XGBoost, ODTE, and ODTE-T. The benchmark uses ten repetitions of five-fold cross-validation with shared splits and 100 estimators per configuration. ODTE beat default XGBoost on **31 of 49 datasets**, compared with **32 of 49** in the paper. Its average advantage was **1.22 percentage points** versus **1.35** in the paper.

## Files

- [Notebook](NTAMDA_reproduction.ipynb) — data loading, folds, model execution, comparison with the paper, and optional XGBoost diagnostics.
- [Python benchmark runner](run_odte_benchmark.py) — optional terminal entry point for the four-model benchmark.
- [Report](report/ODTE_Reproduction_Report.pdf) and [LaTeX source](report/ODTE_Reproduction_Report.tex) — methods, results, diagnostics, and the per-dataset appendix. The source, table fragments, and figure are in `report/`.
- [Presentation](ODTE.pptx), [speaking notes](ODTE_Speaking_Script_English_Updated.docx), and the [Beamer accuracy table](ODTE_Accuracy_Table.pdf).
- [Fold indices](results/cv_splits.json), [published settings and values](odte_reference.json), [run settings](results/full/settings.json), [fold metrics](results/full/fold_metrics.csv), and [paper comparison](results/full/paper_comparison.csv).

## Reproduce the benchmark

Use Python 3.12 and Git. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare_data.py
```

The data-preparation script downloads the [authors' Zenodo archive](https://zenodo.org/records/13119174), converts it to CSV, and verifies all 49 file hashes against the saved folds. If you have the archive already, use `python prepare_data.py --archive datasets.zip`.

Open the notebook with this Python environment. The default switches display the saved benchmark. To train all models from scratch, enable `train_full_benchmark` in **Start or resume the full benchmark**. The notebook saves new outputs separately and resumes completed blocks when that cell runs again. XGBoost checks can be run separately using `rerun_diagnostics` after the setup cells.

For a terminal run, use `python run_odte_benchmark.py --workers 4`. The script saves its output in `results/cli_rerun/`.

## Sources

- Montañana, Gámez, and Puerta, [ODTE paper](https://doi.org/10.1016/j.eswa.2025.126833).
- [ODTE source](https://github.com/Doctorado-ML/Odte) and [STree source](https://github.com/Doctorado-ML/STree), pinned in `requirements.txt`.
- [Published ODTE-T settings](https://github.com/Doctorado-ML/Odte/wiki/Optimized-hyperparameters-for-ODTE).
- [Random Forest source](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/ensemble/_forest.py) and [XGBoost source](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/sklearn.py).
