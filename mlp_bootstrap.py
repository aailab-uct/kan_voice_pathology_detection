"""
Bootstrap the best Adam-tuned MLP for each dataset, as in kan_adam_training.py.

Select architecture, activation, label smoothing and learning rate from the completed
10-fold Adam tuning results in results_mlp_adam. By default, selection maximizes the
mean of each fold's maximum test UAR, matching analyze_results_mlp_adam.py and the
article tables. --criterion mean_curve instead maximizes the mean test UAR curve.
Only this selected configuration is evaluated; no learning-rate search is repeated.

Evaluation uses the same 10x repeated stratified 10-fold CV, seeds (42 + repetition),
training-only MinMax scaling/SMOTE, float64 full-batch Adam and 500 training steps as
kan_adam_training.py. Existing predictions in results_mlp_adam_repeated are reused;
missing folds are trained and saved there in the mlp_adam_training.py format. The old
single-CV tuning pickles contain no predictions and are used only for selection.

src/repeated_cv.py supplies step selection, fold mean/std, pooled out-of-fold metrics
and recording-level percentile bootstrap confidence intervals (95%, 2000 resamples
by default, with the same sample draw shared across repetitions). These intervals
condition on the selected configuration and step; they do not include uncertainty
from hyperparameter selection.

Selections and summary_<step rule>.csv are saved separately in results_mlp_bootstrap.
Architectures in metadata omit the implicit two-unit output layer.

Usage:
    python mlp_bootstrap.py --select-only
    python mlp_bootstrap.py
    python mlp_bootstrap.py --sex women --n-repeats 10 --n-boot 2000
    python mlp_bootstrap.py --criterion mean_curve --step-rule last
"""
import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from mlp_adam_training import MLP, STEPS, fit
from mlp_lbfgs_pipeline import (DATASETS, DEVICE, N_SPLITS, RANDOM_SEED,
                                available_sexes, set_seed, to_torch_dataset)
from src.prepared_folds import get_prepared_folds
from src.repeated_cv import STEP_RULES, evaluate, print_summary

ADAM_ROOT = Path("results_mlp_adam")
RESULTS_ROOT = Path("results_mlp_adam_repeated")
OUTPUT_ROOT = Path("results_mlp_bootstrap")
CRITERIA = ("per_fold_max", "mean_curve")
CONFIG_KEYS = ("arch", "activation", "smoothing", "lr")
TUNING_FILE = re.compile(r"mlp_res_(\d+)\.pickle")


def select_best(sex, adam_root=ADAM_ROOT, criterion="per_fold_max"):
    """Select a complete Adam tuning configuration, with sorted-order tie breaking."""
    if criterion not in CRITERIA:
        raise ValueError(f"Unknown criterion {criterion}, use one of {CRITERIA}")
    best = None
    for arch_dir in sorted(Path(adam_root).glob(f"*/{sex}/*")):
        files = {int(match.group(1)): path
                 for path in arch_dir.glob("mlp_res_*.pickle")
                 if (match := TUNING_FILE.fullmatch(path.name))}
        if set(files) != set(range(1, N_SPLITS + 1)):
            continue  # never select an incomplete tuning configuration
        curves, config = [], None
        for fold in range(1, N_SPLITS + 1):
            with files[fold].open("rb") as handle:
                result = pickle.load(handle)
            current = result["config"]
            if current.get("optimizer") != "Adam" or current.get("sex") != sex:
                raise ValueError(f"Unexpected tuning metadata in {files[fold]}")
            if config is not None and any(current[key] != config[key] for key in CONFIG_KEYS):
                raise ValueError(f"Inconsistent tuning configuration in {arch_dir}")
            config = current
            curve = np.asarray(result["test_uar"], dtype=float)
            if curve.shape != (STEPS,) or not np.isfinite(curve).all():
                raise ValueError(f"Expected {STEPS} finite test UAR values in {files[fold]}")
            curves.append(curve)
        curves = np.stack(curves)
        mean_curve = np.mean(curves, axis=0)
        score = (np.mean(np.max(curves, axis=1)) if criterion == "per_fold_max"
                 else np.max(mean_curve))
        if best is None or score > best["tuning_uar"]:
            best = {key: config[key] for key in CONFIG_KEYS}
            best.update({"selection": config.get("selection", "pooled"),
                         "tuning_uar": float(score), "tuning_criterion": criterion,
                         "tuning_source": str(arch_dir.resolve())})
    if best is None:
        raise FileNotFoundError(
            f"No complete {N_SPLITS}-fold MLP Adam tuning results for {sex} in {adam_root}.")
    return best


def load_run(path, best, sex, rep, idx, test_index):
    """Load a cached prediction run only if its configuration and split match."""
    with path.open("rb") as handle:
        result = pickle.load(handle)
    config = result.get("config", {})
    expected = {**{key: best[key] for key in CONFIG_KEYS}, "sex": sex,
                "optimizer": "Adam", "steps": STEPS, "seed": RANDOM_SEED + rep}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Cached configuration does not match the requested run: {path}")
    if (result.get("rep") != rep or result.get("fold") != idx
            or not np.array_equal(result.get("test_index"), test_index)):
        raise ValueError(f"Cached fold indices do not match the requested split: {path}")
    predictions = np.asarray(result.get("test_pred"))
    if (predictions.shape != (STEPS, len(test_index))
            or not np.isin(predictions, [0, 1]).all()
            or np.asarray(result.get("test_uar")).shape != (STEPS,)):
        raise ValueError(f"Missing or invalid per-step predictions/metrics in {path}")
    return result


def collect_runs(X, y, sex, best, n_repeats, results_root):
    """Reuse repeated-CV runs and train only missing folds of the selected setting."""
    setting = f"{best['activation']}_smoothing{best['smoothing']}_lr{best['lr']}"
    arch_name = "_".join(str(width) for width in best["arch"])
    result_dir = Path(results_root).joinpath(setting, sex, arch_name)
    runs = []
    for rep in range(n_repeats):
        splits = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED + rep)
        prepared = None
        for idx, (_, test_index) in enumerate(splits.split(X, y)):
            path = result_dir.joinpath(f"mlp_res_r{rep + 1}_f{idx + 1}.pickle")
            if path.exists():
                runs.append(load_run(path, best, sex, rep, idx, test_index))
                continue
            # Scaling and SMOTE are unnecessary when all predictions are already cached.
            if prepared is None:
                prepared = get_prepared_folds(X, y, n_splits=N_SPLITS,
                                              random_state=RANDOM_SEED + rep)
            fold = prepared[idx]
            set_seed(RANDOM_SEED + rep)
            model = MLP(best["arch"], best["activation"]).to(DEVICE)
            result = fit(model, to_torch_dataset(fold), best["lr"], best["smoothing"], steps=STEPS)
            result.update({"rep": rep, "fold": idx, "test_index": fold["test_index"]})
            result["config"] = {**best, "sex": sex, "repetition": rep + 1,
                                "fold": idx + 1, "optimizer": "Adam", "steps": STEPS,
                                "seed": RANDOM_SEED + rep}
            result_dir.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as handle:
                pickle.dump(result, handle)
            runs.append(result)
            print(f"{sex} lr {best['lr']} repetition {rep + 1} fold {idx + 1}: "
                  f"final test UAR {result['test_uar'][-1]:.4f}")
    return setting, runs


def main(sexes=None, select_only=False, n_repeats=10, step_rule="best_mean", n_boot=2000,
         criterion="per_fold_max", adam_root=ADAM_ROOT, results_root=RESULTS_ROOT,
         output_root=OUTPUT_ROOT):
    """Evaluate one already tuned MLP per dataset with the shared KAN bootstrap."""
    if n_repeats < 1 or n_boot < 1:
        raise ValueError("n_repeats and n_boot must be positive")
    if step_rule not in STEP_RULES:
        raise ValueError(f"Unknown step rule {step_rule}, use one of {STEP_RULES}")
    sexes = sexes or available_sexes()
    best_configs = {sex: select_best(sex, adam_root, criterion) for sex in sexes}
    for sex, best in best_configs.items():
        print(f"BEST {sex} ({criterion}): {best}")
    if select_only:
        return best_configs

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    evaluations = {}
    for sex, best in best_configs.items():
        with output_root.joinpath(f"selection_{sex}.json").open("w", encoding="utf-8") as handle:
            json.dump(best, handle, indent=2)
        with np.load(DATASETS.joinpath(sex, "datasets.npz")) as data:
            X, y = data["X"], data["y"]
        setting, runs = collect_runs(X, y, sex, best, n_repeats, results_root)
        print(f"{sex}: evaluating {len(runs)} folds at lr {best['lr']}")
        evaluations[(sex, setting)] = evaluate(runs, y, rule=step_rule, n_boot=n_boot,
                                               seed=RANDOM_SEED)
    summary = print_summary(evaluations, f"Best MLP Adam - {n_repeats}x repeated stratified "
                                         f"{N_SPLITS}-fold CV, step rule: {step_rule}, "
                                         f"{n_boot} bootstrap resamples")
    summary.to_csv(output_root.joinpath(f"summary_{step_rule}.csv"), index=False)
    return summary


def positive_int(value):
    """argparse type for positive counts."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args():
    """Command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--sex", dest="sexes", nargs="+", choices=available_sexes(), default=None,
                        help="dataset(s) to evaluate (default: all)")
    parser.add_argument("--select-only", action="store_true", help="only print the tuned configs")
    parser.add_argument("--criterion", choices=CRITERIA, default="per_fold_max",
                        help="Adam tuning selection criterion (default: existing MLP analysis)")
    parser.add_argument("--n-repeats", type=positive_int, default=10,
                        help="repetitions of stratified 10-fold CV (default: 10)")
    parser.add_argument("--step-rule", choices=STEP_RULES, default="best_mean",
                        help="training step evaluated, as in kan_adam_training.py")
    parser.add_argument("--n-boot", type=positive_int, default=2000, help="bootstrap resamples")
    parser.add_argument("--adam-root", type=Path, default=ADAM_ROOT, help="Adam tuning results")
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT,
                        help="repeated-CV predictions to reuse; missing folds are saved here")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT,
                        help="directory for selected configs and bootstrap summaries")
    return parser.parse_args()


if __name__ == "__main__":
    main(**vars(parse_args()))
