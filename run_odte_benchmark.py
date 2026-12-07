import argparse
import fcntl
import json
import platform
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from odte import Odte
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/datasets"
RESULTS = ROOT / "results"
FULL = RESULTS / "cli_rerun"
MODELS = ("Random Forest", "XGBoost", "ODTE", "ODTE-T")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, frame):
    temporary = path.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def fit_dataset(name, saved, tuned, progress_path=None):
    data = pd.read_csv(DATA / f"{name}.csv")
    X = data.drop(columns="clase").to_numpy()
    y = LabelEncoder().fit_transform(data["clase"])
    tree_params = tuned["be_hyperparams"]
    ensemble_params = {k: v for k, v in tuned.items() if k not in ("n_jobs", "n_estimators", "be_hyperparams")}
    rows = []
    n_folds = len(saved["folds"])
    if progress_path is not None:
        write_json(progress_path, {"dataset": name, "folds_complete": 0, "folds_total": n_folds})

    with threadpool_limits(limits=1):
        for split in saved["folds"]:
            seed = 10 * split["seed"] + split["fold"]
            common = dict(n_estimators=100, n_jobs=1, random_state=seed)
            models = (
                RandomForestClassifier(**common),
                XGBClassifier(**common),
                Odte(**common),
                Odte(**common, **ensemble_params, be_hyperparams=json.dumps(tree_params)),
            )
            train, test = split["train"], split["test"]
            X_train, X_test, y_train, y_test = X[train], X[test], y[train], y[test]

            for label, model in zip(MODELS, models):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    start = time.perf_counter()
                    model.fit(X_train, y_train)
                    fit_seconds = time.perf_counter() - start
                    start = time.perf_counter()
                    predictions = model.predict(X_test)
                    predict_seconds = time.perf_counter() - start

                if label == "XGBoost":
                    trees = model.get_booster().trees_to_dataframe()
                    n_trees, n_nodes = trees["Tree"].nunique(), len(trees)
                elif label == "Random Forest":
                    n_trees = len(model.estimators_)
                    n_nodes = sum(tree.tree_.node_count for tree in model.estimators_)
                else:
                    n_trees, n_nodes = len(model.estimators_), model.get_nodes()

                rows.append({
                    "dataset": name, "model": label, "repeat": split["repeat"], "fold": split["fold"],
                    "cv_seed": split["seed"], "model_seed": seed, "test_rows": len(test),
                    "accuracy": np.mean(predictions == y_test), "fit_seconds": fit_seconds,
                    "predict_seconds": predict_seconds, "n_trees": n_trees, "n_nodes": n_nodes,
                    "nodes_per_tree": n_nodes / n_trees, "n_warnings": len(caught),
                    "warnings": " | ".join(dict.fromkeys(f"{w.category.__name__}: {w.message}" for w in caught)),
                    "phase": "full",
                })

            if progress_path is not None:
                write_json(progress_path, {"dataset": name, "folds_complete": len(rows) // len(MODELS), "folds_total": n_folds})

    return pd.DataFrame(rows)


def validate_dataset(frame, name, saved):
    expected = {
        (name, model, s["repeat"], s["fold"], s["seed"], 10 * s["seed"] + s["fold"], len(s["test"]))
        for s in saved["folds"] for model in MODELS
    }
    keys = ["dataset", "model", "repeat", "fold", "cv_seed", "model_seed", "test_rows"]
    if len(frame) != len(expected) or set(frame[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError(f"Incomplete or mismatched fold results for {name}.")
    values = frame[["accuracy", "fit_seconds", "predict_seconds", "n_trees", "n_nodes"]]
    if not np.isfinite(values.to_numpy()).all() or not frame["accuracy"].between(0, 1).all():
        raise ValueError(f"Invalid metrics for {name}.")


def summarize(datasets, reference):
    metrics = pd.concat([pd.read_csv(FULL / "by_dataset" / f"{name}.csv") for name in sorted(datasets)], ignore_index=True)
    summary = metrics.groupby(["dataset", "model"], sort=False).agg(
        folds=("accuracy", "size"),
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        fit_seconds_mean=("fit_seconds", "mean"),
        predict_seconds_mean=("predict_seconds", "mean"),
        nodes_per_tree_mean=("nodes_per_tree", "mean"),
        total_nodes_mean=("n_nodes", "mean"),
        warnings=("n_warnings", "sum"),
    ).reset_index()
    published = pd.DataFrame([
        {"dataset": dataset, "model": model, "paper_table": m["table"], "paper_accuracy_mean": m["mean"],
         "paper_accuracy_std": m["std"]}
        for dataset, models in reference.items() for model, m in models.items()
    ])
    comparison = summary.merge(published, on=["dataset", "model"], validate="one_to_one")
    comparison["accuracy_delta_pp"] = 100 * (comparison["accuracy_mean"] - comparison["paper_accuracy_mean"])
    matched = comparison.pivot(index="dataset", columns="model", values=["accuracy_mean", "paper_accuracy_mean"])
    pair = pd.DataFrame({
        "paper_odte_minus_xgb_pp": 100 * (matched["paper_accuracy_mean"]["ODTE"] - matched["paper_accuracy_mean"]["XGBoost"]),
        "local_odte_minus_xgb_pp": 100 * (matched["accuracy_mean"]["ODTE"] - matched["accuracy_mean"]["XGBoost"]),
    }).round(10)
    pair["order_changed"] = np.sign(pair["paper_odte_minus_xgb_pp"]) != np.sign(pair["local_odte_minus_xgb_pp"])
    for name, table in [("fold_metrics", metrics), ("summary", summary), ("paper_comparison", comparison),
                        ("odte_vs_xgboost", pair.reset_index())]:
        write_csv(FULL / f"{name}.csv", table)


def run(workers):
    started = time.monotonic()
    folds_path = RESULTS / "cv_splits.json"
    reference_path = ROOT / "odte_reference.json"
    splits = load_json(folds_path)["datasets"]
    reference = load_json(reference_path)
    tuned = reference["tuned_settings"]
    packages = {name: version(name) for name in (
        "numpy", "pandas", "scipy", "scikit-learn", "xgboost", "Odte", "STree", "threadpoolctl"
    )}
    for name, saved in splits.items():
        if sha256((DATA / f"{name}.csv").read_bytes()).hexdigest() != saved["csv_sha256"]:
            raise ValueError(f"Dataset has changed since splitting: {name}")
    settings = {
        "packages": packages,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cv_splits_sha256": sha256(folds_path.read_bytes()).hexdigest(),
        "reference_sha256": sha256(reference_path.read_bytes()).hexdigest(),
        "source_commits": {
            "Odte": "561a1c2344f7ee5636980995b300bed0470f1734",
            "STree": "5d56c8a5c824f7b821e83ff30ee379e447904986",
            "Odte wiki": reference["wiki_commit"],
        },
        "results_origin": "full run only",
        "n_estimators": 100,
        "workers_per_model": 1,
        "model_seed_rule": "10 * CV seed + fold number (1-based)",
    }
    if set(splits) != set(tuned) or len(splits) != 49:
        raise ValueError("The published configurations must match all 49 datasets.")
    settings_path = FULL / "settings.json"
    if settings_path.exists() and load_json(settings_path) != settings:
        raise ValueError("Run settings differ from the saved checkpoint.")
    write_json(settings_path, settings)
    shards = FULL / "by_dataset"
    shards.mkdir(exist_ok=True)
    in_progress = FULL / "in_progress"
    in_progress.mkdir(exist_ok=True)
    for path in in_progress.glob("*.json*"):
        path.unlink()
    completed, failures = set(), {}

    def update_progress(state):
        write_json(FULL / "progress.json", {
            "state": state, "completed": sorted(completed), "failed": failures,
            "remaining": sorted(set(splits) - completed - failures.keys()),
            "dataset_workers": workers, "session_seconds": round(time.monotonic() - started, 1),
        })

    for name in splits:
        checkpoint = shards / f"{name}.csv"
        if checkpoint.is_file():
            saved_metrics = pd.read_csv(checkpoint)
            validate_dataset(saved_metrics, name, splits[name])
            if not saved_metrics["phase"].eq("full").all():
                raise ValueError(f"The checkpoint for {name} contains results from a different run.")
            completed.add(name)

    pending = sorted(splits.keys() - completed, key=lambda name: splits[name]["n_rows"], reverse=True)
    update_progress("running")
    print(f"Starting with {len(completed)}/49 complete; {workers} dataset workers.", flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(fit_dataset, name, splits[name], tuned[name], in_progress / f"{name}.json"): name
                    for name in pending}
            for job in as_completed(jobs):
                name = jobs[job]
                try:
                    frame = job.result()
                    validate_dataset(frame, name, splits[name])
                    write_csv(shards / f"{name}.csv", frame)
                    completed.add(name)
                    print(f"{len(completed)}/49 complete: {name}; {frame['n_warnings'].sum()} warnings.", flush=True)
                except Exception as error:
                    failures[name] = f"{type(error).__name__}: {error}"
                    traceback.print_exc()
                (in_progress / f"{name}.json").unlink(missing_ok=True)
                update_progress("running")

    if failures:
        update_progress("failed")
        raise RuntimeError(f"{len(failures)} datasets failed. See progress.json and the run log.")
    summarize(splits, reference["published_accuracy"])
    update_progress("complete")
    print("Saved complete results and the comparison with Tables 3 and 4.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run or resume the ODTE benchmark.")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9), metavar="1–8")
    args = parser.parse_args()
    FULL.mkdir(exist_ok=True)
    with (FULL / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.workers)
