"""
Bootstrap the tuned classifiers from ml_pipeline.py, as in mlp_bootstrap.py.

For each dataset and classifier (kNN, polynomial/RBF SVM, Gaussian NB, random forest,
AdaBoost), select the first row with the highest mean_test_uar in the existing
results/<sex>/<classifier>/results.csv. Hyperparameter tuning is not repeated.

Evaluate each selected configuration with 10x repeated stratified 10-fold CV. Repetition
r uses seed 42 + r for the split, SMOTE and stochastic classifiers. Fresh pipelines from
ml_classifier_configs.get_classifier are fitted on each training fold: MinMax scaling
to [0, 1], CustomSMOTE and classification, exactly as in ml_pipeline.py. Test folds are
only transformed and predicted; they are never resampled. Unlike the neural pipelines,
the ML pipeline does not cast preprocessed inputs to float32 or scale to [-1, 1].

src/repeated_cv.evaluate supplies the same fold mean/std, pooled out-of-fold metrics
averaged across repetitions, and recording-level percentile bootstrap CIs as
mlp_bootstrap.py (95%, 2000 resamples by default). The same recording draw is used across
repetitions. Each fitted classifier supplies one prediction step, so no training-step
selection is needed. Intervals condition on the tuned configuration and do not account
for hyperparameter selection uncertainty.

Prediction runs are saved in results_ml_repeated/<sex>/<classifier>/<parameter hash>/
ml_res_r<repetition>_f<fold>.pickle. Matching runs are reused, making execution resumable.
Selections and summary.csv are saved separately in results_ml_bootstrap.

Usage:
    python ml_bootstrap.py --select-only
    python ml_bootstrap.py
    python ml_bootstrap.py --sex women --classifier svm_rbf knn
    python ml_bootstrap.py --n-repeats 10 --n-boot 2000
"""
import argparse
import ast
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from ml_classifier_configs import get_classifier
from src.repeated_cv import evaluate, metrics_from_counts, print_summary

RANDOM_SEED = 42
N_SPLITS = 10
DATASETS = Path("training_data")
TUNING_ROOT = Path("results")
RESULTS_ROOT = Path("results_ml_repeated")
OUTPUT_ROOT = Path("results_ml_bootstrap")
CLASSIFIERS = ("knn", "svm_poly", "svm_rbf", "gauss_nb", "random_forest", "adaboost")


def available_sexes(data_root=DATASETS):
    """Dataset directories containing datasets.npz."""
    return sorted(path.parent.name for path in Path(data_root).glob("*/datasets.npz"))


def select_best(sex, classifier, tuning_root=TUNING_ROOT):
    """Highest mean tuning UAR, with the original CSV order resolving ties."""
    if classifier not in CLASSIFIERS:
        raise ValueError(f"Unknown classifier {classifier}, use one of {CLASSIFIERS}")
    source = Path(tuning_root).joinpath(sex, classifier, "results.csv")
    results = pd.read_csv(source)
    scores = pd.to_numeric(results["mean_test_uar"], errors="coerce")
    valid = scores[np.isfinite(scores) & scores.between(0, 1)]
    if valid.empty:
        raise ValueError(f"No finite mean_test_uar in [0, 1] in {source}")
    row_index = valid.idxmax()
    # GridSearchCV writes a Python dict representation, not JSON. Never execute it.
    params = ast.literal_eval(results.loc[row_index, "params"])
    if (not isinstance(params, dict) or not params
            or any(not isinstance(key, str) or not key.startswith("classifier__")
                   for key in params)):
        raise ValueError(f"Expected classifier parameter dictionary in {source}, row {row_index}")
    pipeline, _ = get_classifier(classifier, random_seed=RANDOM_SEED)
    pipeline.set_params(**params)  # check names against the actual classifier factory
    return {"classifier": classifier, "params": params, "tuning_uar": float(scores[row_index]),
            "tuning_source": str(source.resolve()), "tuning_row": int(row_index)}


def dataset_fingerprint(X, y):
    """Include data content, ordering, shapes and dtypes in cache validation."""
    digest = hashlib.sha256()
    for array in (X, y):
        array = np.ascontiguousarray(array)
        digest.update(str((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def load_run(path, config, rep, idx, test_index):
    """Reject cached runs with different data, parameters, seeds or test indices."""
    with path.open("rb") as handle:
        result = pickle.load(handle)
    if result.get("config") != config:
        raise ValueError(f"Cached configuration or dataset does not match: {path}")
    if (result.get("rep") != rep or result.get("fold") != idx
            or not np.array_equal(result.get("test_index"), test_index)):
        raise ValueError(f"Cached fold indices do not match the requested split: {path}")
    predictions = np.asarray(result.get("test_pred"))
    curve = np.asarray(result.get("test_uar"), dtype=float)
    if (predictions.shape != (1, len(test_index)) or not np.isin(predictions, [0, 1]).all()
            or curve.shape != (1,) or not np.isfinite(curve).all()):
        raise ValueError(f"Missing or invalid predictions/metrics in {path}")
    return result


def collect_runs(X, y, sex, best, n_repeats, results_root=RESULTS_ROOT):
    """Fit the tuned pipeline once per fold, reusing matching saved predictions."""
    params = best["params"]
    parameter_hash = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
    result_dir = Path(results_root).joinpath(sex, best["classifier"], parameter_hash)
    fingerprint = dataset_fingerprint(X, y)
    runs = []
    for rep in range(n_repeats):
        seed = RANDOM_SEED + rep
        splits = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for idx, (train_index, test_index) in enumerate(splits.split(X, y)):
            config = {"sex": sex, "classifier": best["classifier"], "params": params,
                      "seed": seed, "n_splits": N_SPLITS, "dataset_fingerprint": fingerprint}
            path = result_dir.joinpath(f"ml_res_r{rep + 1}_f{idx + 1}.pickle")
            if path.exists():
                runs.append(load_run(path, config, rep, idx, test_index))
                continue

            pipeline, _ = get_classifier(best["classifier"], random_seed=seed)
            pipeline.set_params(**params)
            pipeline.fit(X[train_index], y[train_index])
            predictions = np.asarray(pipeline.predict(X[test_index]))
            if predictions.shape != (len(test_index),) or not np.isin(predictions, [0, 1]).all():
                raise ValueError("Classifiers must return one binary label (0/1) per recording")
            labels = y[test_index]
            tp = int(np.sum((predictions == 1) & (labels == 1)))
            tn = int(np.sum((predictions == 0) & (labels == 0)))
            fp = int(np.sum((predictions == 1) & (labels == 0)))
            fn = int(np.sum((predictions == 0) & (labels == 1)))
            metrics = metrics_from_counts(tp, tn, fp, fn)
            result = {"rep": rep, "fold": idx, "test_index": test_index,
                      "test_pred": predictions.astype(np.int8)[None, :],
                      "test_uar": [float(metrics["uar"])],
                      "test_acc": [float(metrics["accuracy"])],
                      "test_tp": [tp], "test_tn": [tn], "test_fp": [fp], "test_fn": [fn],
                      "config": config}
            result_dir.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as handle:
                pickle.dump(result, handle)
            runs.append(result)
            print(f"{sex} {best['classifier']} repetition {rep + 1} fold {idx + 1}: "
                  f"test UAR {metrics['uar']:.4f}", flush=True)
    return runs


def main(sexes=None, classifiers=None, select_only=False, n_repeats=10, n_boot=2000,
         tuning_root=TUNING_ROOT, results_root=RESULTS_ROOT, output_root=OUTPUT_ROOT,
         data_root=DATASETS):
    """Select and bootstrap the best configuration of each requested classifier."""
    if n_repeats < 1 or n_boot < 1:
        raise ValueError("n_repeats and n_boot must be positive")
    sexes = sexes or available_sexes(data_root)
    classifiers = classifiers or CLASSIFIERS
    if not sexes:
        raise FileNotFoundError(f"No datasets.npz files found in {data_root}")
    best_configs = {sex: {name: select_best(sex, name, tuning_root) for name in classifiers}
                    for sex in sexes}
    for sex, configs in best_configs.items():
        for name, best in configs.items():
            print(f"BEST {sex} {name}: {best}", flush=True)
    if select_only:
        return best_configs

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    evaluations = {}
    for sex, configs in best_configs.items():
        with output_root.joinpath(f"selection_{sex}.json").open("w", encoding="utf-8") as handle:
            json.dump(configs, handle, indent=2)
        with np.load(Path(data_root).joinpath(sex, "datasets.npz")) as data:
            X, y = data["X"], data["y"]
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or set(np.unique(y)) != {0, 1}:
            raise ValueError(f"Expected a feature matrix and binary 0/1 labels for {sex}")
        if np.min(np.bincount(y.astype(int))) < N_SPLITS:
            raise ValueError(f"Each class needs at least {N_SPLITS} recordings for {sex}")
        for name, best in configs.items():
            runs = collect_runs(X, y, sex, best, n_repeats, results_root)
            print(f"{sex} {name}: evaluating {len(runs)} folds", flush=True)
            evaluations[(sex, name)] = evaluate(runs, y, rule="last", n_boot=n_boot,
                                                seed=RANDOM_SEED)
    summary = print_summary(evaluations, f"Tuned ML classifiers - {n_repeats}x repeated stratified "
                                         f"{N_SPLITS}-fold CV, {n_boot} bootstrap resamples")
    summary.to_csv(output_root.joinpath("summary.csv"), index=False)
    return summary


def positive_int(value):
    """argparse type for positive repetition/bootstrap counts."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args():
    """Command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--sex", dest="sexes", nargs="+", default=None,
                        help="dataset(s) to evaluate (default: all in --data-root)")
    parser.add_argument("--classifier", "--classifiers", dest="classifiers", nargs="+",
                        choices=CLASSIFIERS, default=None, help="classifier(s) (default: all six)")
    parser.add_argument("--select-only", action="store_true", help="only print tuned configurations")
    parser.add_argument("--n-repeats", type=positive_int, default=10,
                        help="repetitions of stratified 10-fold CV (default: 10)")
    parser.add_argument("--n-boot", type=positive_int, default=2000, help="bootstrap resamples")
    parser.add_argument("--tuning-root", type=Path, default=TUNING_ROOT, help="ML grid-search CSVs")
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT,
                        help="directory for resumable repeated-CV predictions")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT,
                        help="directory for selections and bootstrap summary")
    parser.add_argument("--data-root", type=Path, default=DATASETS, help="prepared datasets")
    return parser.parse_args()


if __name__ == "__main__":
    main(**vars(parse_args()))
