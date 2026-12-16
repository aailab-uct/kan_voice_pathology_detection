"""This script analyzes the nested cross-validation results of kan_params_search.py.

For each sex it reports the configuration selected by the inner CV in every outer fold
and the performance of the retrained model on the held-out outer test fold.
"""
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

RESULTS_PATH = Path("results_kan_params_nested")
PLOT = False  # plot inner validation UAR curves of the selected configurations


def load_outer_folds(sex_dir):
    """
    Load the selected configuration and outer test results of every finished outer fold.
    :param sex_dir: results directory for one sex
    :return: list of dicts stored by kan_params_search.py (one per finished outer fold)
    """
    folds = []
    for outer_dir in sorted(sex_dir.glob("outer_*"), key=lambda path: int(path.name.split("_")[1])):
        best_file = outer_dir.joinpath("best.pickle")
        if not best_file.exists():
            print(f"  {outer_dir.name}: not finished yet, skipped")
            continue
        with open(best_file, "rb") as input_file:
            fold = pickle.load(input_file)
        fold["name"] = outer_dir.name
        folds.append(fold)
    return folds


def outer_metrics(fold):
    """
    Compute outer test metrics from the last training step of the retrained model.
    """
    results = fold["outer_results"]
    tp = float(results["test_tp"][-1])
    tn = float(results["test_tn"][-1])
    fp = float(results["test_fp"][-1])
    fn = float(results["test_fn"][-1])
    return {
        "uar": float(results["test_uar"][-1]),
        "acc": float(results["test_acc"][-1]),
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
    }


def inner_uar_curves(sex_dir, fold):
    """
    Load the per-step validation UAR curves of the selected configuration from the inner CV.
    """
    arch_dir = sex_dir.joinpath(fold["name"], "inner", fold["settings"],
                                "_".join(str(width) for width in fold["arch"]))
    curves = []
    for result_file in sorted(arch_dir.glob("kan_res_*.pickle")):
        with open(result_file, "rb") as input_file:
            curves.append(np.asarray(pickle.load(input_file)["test_uar"], dtype=float))
    return curves


for sex_dir in sorted(path for path in RESULTS_PATH.iterdir() if path.is_dir()):
    sex = sex_dir.name
    print(f"=== {sex} ===")
    folds = load_outer_folds(sex_dir)
    if not folds:
        print("  no finished outer folds")
        continue

    metrics = []
    for fold in folds:
        fold_metrics = outer_metrics(fold)
        metrics.append(fold_metrics)
        print(f"  {fold['name']}: {fold['settings']} arch {fold['arch']} steps {fold['steps']} | "
              f"inner uar {fold['inner_uar']:.4f} | outer uar {fold_metrics['uar']:.4f}, "
              f"acc {fold_metrics['acc']:.4f}, sens {fold_metrics['sensitivity']:.4f}, "
              f"spec {fold_metrics['specificity']:.4f}")

    print(f"  nested CV ({len(folds)} outer folds):")
    for metric in ("uar", "acc", "sensitivity", "specificity"):
        values = [fold_metrics[metric] for fold_metrics in metrics]
        print(f"    {metric}: {np.nanmean(values):.4f} +- {np.nanstd(values):.4f}")

    # how stable is the model selection across the outer folds
    selections = Counter(f"{fold['settings']} arch {fold['arch']}" for fold in folds)
    print("  selected configurations:")
    for selection, count in selections.most_common():
        print(f"    {count}x {selection}")

    if PLOT:
        plt.figure(figsize=(10, 6))
        for fold in folds:
            curves = inner_uar_curves(sex_dir, fold)
            if curves:
                mean_curve = np.nanmean(np.stack(curves), axis=0)
                plt.plot(range(1, len(mean_curve) + 1), mean_curve,
                         marker="o", label=f"{fold['name']}: {fold['arch']}")
        plt.xlabel("Step")
        plt.ylabel("Mean inner validation UAR")
        plt.title(f"Selected configurations - {sex}")
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.show()
