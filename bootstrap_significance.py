"""
Compare tuned KAN, MLP and ML classifiers separately within men and women.

No training is performed. KAN's best learning rate is selected by pooled UAR in its
saved bootstrap summary; MLP uses its bootstrap summary (the already tuned model),
and each ML classifier uses its tuned parameters. All other reported metrics use
these same UAR-selected models. Selected configurations are recorded in models.json.

For each pair, the statistic is metric(A) - metric(B), where each metric is computed
from pooled out-of-fold predictions in each repetition and averaged across repeats.
Recording-level bootstrap resampling uses the SAME recording weights for all models
and repetitions, matching src/repeated_cv.py. Percentile intervals are for the paired
difference, not the difference of the endpoints of two individual model intervals.

Two-sided paired permutation tests independently swap the two models' predictions for
each recording, keeping all repetitions of that recording together. The p-value is
P(|null difference| >= |observed difference|), with a +1 correction for Monte Carlo
tests. Small problems are enumerated exactly when 2**n_samples <= n_perm. Holm-adjusted
p-values control the family-wise error rate over ALL pairs, sexes and requested metrics
in this invocation. Significant decisions use adjusted p-values; bootstrap confidence
intervals are marginal, NOT adjusted for multiple comparisons. UAR is the default
primary metric; --metrics can request other metrics without changing model selection.

These are exploratory comparisons conditional on selected configurations, steps and
fitted CV predictions. Selection on these data and dependence induced by overlapping
training sets are not removed by the test. Training/selection uncertainty is not
estimated. The sampling unit is a recording, as in the bootstrap scripts; inference
at speaker level requires speaker IDs and grouped resampling/CV.

References:
https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html
https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html

Usage:
    python bootstrap_significance.py
    python bootstrap_significance.py --sex women --models kan mlp svm_rbf adaboost
    python bootstrap_significance.py --metrics uar mcc sensitivity specificity bm gm accuracy
    python bootstrap_significance.py --n-boot 20000 --n-perm 50000
"""
import argparse
import hashlib
import itertools
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.repeated_cv import METRICS, STEP_RULES, metrics_from_counts, select_steps

MODELS = ("kan", "mlp", "knn", "svm_poly", "svm_rbf", "gauss_nb", "random_forest", "adaboost")
N_SPLITS = 10
BASE_SEED = 42  # seed of the saved CV runs, independent of the inference RNG seed


def best_summary_row(path, sex, model):
    """Select by saved pooled UAR; stable setting order breaks ties."""
    summary = pd.read_csv(path)
    rows = summary[(summary.sex == sex) & (summary.metric == "uar")]
    if model not in ("kan", "mlp"):
        rows = rows[rows.setting == model]
    rows = rows[np.isfinite(rows.estimate)]
    if rows.empty:
        raise ValueError(f"No UAR results for {sex} {model} in {path}")
    rows = rows.sort_values("setting", kind="stable")
    return rows.loc[rows.estimate.idxmax()]


def model_source(sex, model, args):
    """Resolve the exact saved prediction directory represented by a summary."""
    if model in ("kan", "mlp"):
        root = getattr(args, f"{model}_root")
        summary = getattr(args, f"{model}_summary")
        row = best_summary_row(summary, sex, model)
        dirs = sorted(path for path in root.joinpath(row.setting, sex).iterdir()
                      if path.is_dir() and any(path.glob(f"{model}_res_r*_f*.pickle")))
        if len(dirs) != 1:
            raise ValueError(f"Expected exactly one architecture for {sex} {row.setting}: {dirs}")
        return dirs[0], row, None
    row = best_summary_row(args.ml_summary, sex, model)
    selection = args.ml_summary.parent.joinpath(f"selection_{sex}.json")
    with selection.open(encoding="utf-8") as handle:
        params = json.load(handle)[model]["params"]
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
    return args.ml_root.joinpath(sex, model, key), row, params


def fingerprint(X, y):
    """Same dataset fingerprint used by ml_bootstrap.py."""
    digest = hashlib.sha256()
    for array in (X, y):
        array = np.ascontiguousarray(array)
        digest.update(str((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def load_predictions(directory, model, sex, X, y, n_repeats, rule, params=None):
    """Validate complete identical CV splits and assemble (repeats, recordings)."""
    prefix = model if model in ("kan", "mlp") else "ml"
    runs, first_config = [], None
    data_hash = fingerprint(X, y)
    invariant_keys = ("arch", "lr", "smoothing", "activation", "grid", "k", "entropy", "reg",
                      "optimizer", "params", "classifier")
    for rep in range(n_repeats):
        splits = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=BASE_SEED + rep)
        for fold, (_, indices) in enumerate(splits.split(X, y)):
            path = directory.joinpath(f"{prefix}_res_r{rep + 1}_f{fold + 1}.pickle")
            with path.open("rb") as handle:
                run = pickle.load(handle)
            config = run["config"]
            if (run.get("rep") != rep or run.get("fold") != fold
                    or not np.array_equal(run.get("test_index"), indices)
                    or config.get("sex") != sex or config.get("seed") != BASE_SEED + rep):
                raise ValueError(f"Mismatched dataset, fold or seed in {path}")
            if first_config is None:
                first_config = config
            if any(config.get(key) != first_config.get(key) for key in invariant_keys):
                raise ValueError(f"Mixed model configurations in {directory}")
            if params is not None and (config.get("params") != params
                                      or config.get("classifier") != model
                                      or config.get("dataset_fingerprint") != data_hash
                                      or config.get("n_splits") != N_SPLITS):
                raise ValueError(f"ML configuration/data do not match selection in {path}")
            pred = np.asarray(run.get("test_pred"))
            curve = np.asarray(run.get("test_uar"), dtype=float)
            if (curve.ndim != 1 or len(curve) == 0 or not np.isfinite(curve).all()
                    or pred.shape != (len(curve), len(indices))
                    or not np.isin(pred, [0, 1]).all()):
                raise ValueError(f"Invalid prediction curve in {path}")
            runs.append(run)
    lengths = {len(run["test_uar"]) for run in runs}
    if len(lengths) != 1:
        raise ValueError(f"Different training lengths in {directory}")
    steps = select_steps(runs, rule if model in ("kan", "mlp") else "last")
    predictions = np.full((n_repeats, len(y)), -1, dtype=np.int8)
    for run, step in zip(runs, steps):
        indices = run["test_index"]
        pred = np.asarray(run["test_pred"])[step]
        labels = y[indices]
        uar = .5 * (np.mean(pred[labels == 0] == 0) + np.mean(pred[labels == 1] == 1))
        if not np.isclose(uar, run["test_uar"][step], atol=1e-6, rtol=0):
            raise ValueError(f"Saved UAR disagrees with labels/predictions in {directory}")
        predictions[run["rep"], indices] = pred
    if (predictions < 0).any():
        raise ValueError(f"Incomplete out-of-fold predictions in {directory}")
    description = (f"per_fold, median {np.median(steps) + 1:g}" if rule == "per_fold"
                   and model in ("kan", "mlp") else str(steps[0] + 1))
    return predictions, first_config, description


def indicators(predictions, y):
    """Per-recording confusion contributions, shape (recordings, repeats, 4)."""
    positive = y[None, :] == 1
    return np.stack([(predictions == 1) & positive, (predictions == 0) & ~positive,
                     (predictions == 1) & ~positive, (predictions == 0) & positive],
                    axis=-1).transpose(1, 0, 2).astype(float)


def mean_metrics(counts, metrics):
    """Metric of pooled counts in each repeat, then mean across repeats."""
    values = metrics_from_counts(*np.moveaxis(counts, -1, 0))
    return np.stack([np.mean(values[metric], axis=-1) for metric in metrics], axis=-1)


def bootstrap_draws(contributions, metrics, n_boot, seed, batch_size):
    """Joint bootstrap for all models with the same sample draws as repeated_cv.py."""
    n_models, n_samples, n_repeats, _ = contributions.shape
    matrix = contributions.transpose(1, 0, 2, 3).reshape(n_samples, -1)
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, n_models, len(metrics)))
    for start in range(0, n_boot, batch_size):
        size = min(batch_size, n_boot - start)
        weights = rng.multinomial(n_samples, np.full(n_samples, 1 / n_samples), size=size)
        counts = (weights @ matrix).reshape(size, n_models, n_repeats, 4)
        draws[start:start + size] = mean_metrics(counts, metrics)
    return draws


def permutation_pvalues(a, b, metrics, observed, n_perm, seed, batch_size):
    """Paired recording swaps; a recording's repetitions are never split apart."""
    n_samples, n_repeats, _ = a.shape
    exact = n_samples <= 20 and 2 ** n_samples <= n_perm
    total = 2 ** n_samples if exact else n_perm
    rng = np.random.default_rng(seed)
    base = a.sum(axis=0)
    combined = base + b.sum(axis=0)
    change = (b - a).reshape(n_samples, -1)
    exceed = np.zeros(len(metrics), dtype=int)
    for start in range(0, total, batch_size):
        size = min(batch_size, total - start)
        if exact:
            swaps = ((np.arange(start, start + size)[:, None] >> np.arange(n_samples)) & 1)
        else:
            swaps = rng.integers(0, 2, size=(size, n_samples))
        counts_a = base + (swaps @ change).reshape(size, n_repeats, 4)
        differences = mean_metrics(counts_a, metrics) - mean_metrics(combined - counts_a, metrics)
        exceed += np.sum(np.abs(differences) >= np.abs(observed) - 1e-12, axis=0)
    pvalues = exceed / total if exact else (exceed + 1) / (total + 1)
    return pvalues, total, "exact" if exact else "monte_carlo"


def holm_adjust(pvalues):
    """Holm step-down adjustment, with no dependency on statsmodels."""
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues, kind="stable")
    adjusted = np.empty_like(pvalues)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        (len(pvalues) - np.arange(len(pvalues))) * pvalues[order]))
    return adjusted


def compare_models(predictions, y, metrics, n_boot=10000, n_perm=10000,
                   alpha=.05, seed=42, batch_size=256):
    """Return paired differences and unadjusted permutation p-values for one sex."""
    y = np.asarray(y)
    if n_boot < 2 or n_perm < 1 or batch_size < 1 or not 0 < alpha < 1:
        raise ValueError("Need n_boot >= 2, n_perm >= 1, batch_size >= 1 and 0 < alpha < 1")
    if y.ndim != 1 or set(np.unique(y)) != {0, 1}:
        raise ValueError("Labels must be a one-dimensional array containing both 0 and 1")
    names = list(predictions)
    arrays = [np.asarray(predictions[name]) for name in names]
    if (len(names) < 2 or any(array.ndim != 2 or array.shape != arrays[0].shape
                             or array.shape[0] == 0 or array.shape[1] != len(y)
                             or not np.isin(array, [0, 1]).all()
                             for array in arrays)):
        raise ValueError("Need at least two models with aligned binary (repeats, recordings) arrays")
    contributions = np.stack([indicators(array, y) for array in arrays])
    estimates = mean_metrics(contributions.sum(axis=1), metrics)
    boot = bootstrap_draws(contributions, metrics, n_boot, seed, batch_size)
    rows = []
    for i, j in itertools.combinations(range(len(names)), 2):
        delta = estimates[i] - estimates[j]
        pvalues, permutations, method = permutation_pvalues(
            contributions[i], contributions[j], metrics, delta, n_perm, seed + 1, batch_size)
        for k, metric in enumerate(metrics):
            draws = boot[:, i, k] - boot[:, j, k]
            draws = draws[np.isfinite(draws)]
            if len(draws) < 2:
                raise ValueError(f"Too few valid bootstrap draws for {metric}")
            low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
            rows.append({"model_a": names[i], "model_b": names[j], "metric": metric,
                         "estimate_a": estimates[i, k], "estimate_b": estimates[j, k],
                         "difference_a_minus_b": delta[k], "ci_low": low, "ci_high": high,
                         "p_permutation": pvalues[k], "bootstrap_valid": len(draws),
                         "permutations": permutations, "permutation_method": method,
                         "n_recordings": len(y), "n_repeats": arrays[0].shape[0]})
    return pd.DataFrame(rows)


def main(args):
    """Load completed predictions, compare within each sex, then adjust all tests."""
    if not 0 < args.alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if len(set(args.models)) != len(args.models) or len(args.models) < 2:
        raise ValueError("Request at least two distinct models")
    if len(set(args.metrics)) != len(args.metrics) or len(set(args.sex)) != len(args.sex):
        raise ValueError("Sexes and metrics must be distinct")
    tables, manifest = [], {}
    for sex in args.sex:
        with np.load(args.data_root.joinpath(sex, "datasets.npz")) as data:
            X, y = data["X"], data["y"]
        if (X.ndim != 2 or y.ndim != 1 or len(X) != len(y)
                or set(np.unique(y)) != {0, 1} or min(np.sum(y == 0), np.sum(y == 1)) < N_SPLITS):
            raise ValueError(f"Invalid binary dataset or too few samples per class for {sex}")
        predictions, manifest[sex] = {}, {}
        for model in args.models:
            source, summary_row, params = model_source(sex, model, args)
            pred, config, step = load_predictions(source, model, sex, X, y, args.n_repeats,
                                                  args.step_rule, params)
            predictions[model] = pred
            manifest[sex][model] = {"source": str(source.resolve()), "config": config,
                                    "step": step, "summary_setting": summary_row.setting,
                                    "summary_uar": float(summary_row.estimate)}
            print(f"Loaded {sex} {model}: {pred.shape[0]} repetitions, step {step}", flush=True)
        table = compare_models(predictions, y, args.metrics, args.n_boot, args.n_perm,
                               args.alpha, args.seed, args.batch_size)
        table.insert(0, "sex", sex)
        tables.append(table)
    results = pd.concat(tables, ignore_index=True)
    results["p_holm"] = holm_adjust(results.p_permutation)
    results["significant_holm"] = results.p_holm <= args.alpha
    results["higher_model"] = np.where(results.difference_a_minus_b > 0, results.model_a,
                                        np.where(results.difference_a_minus_b < 0, results.model_b, "tie"))
    results["alpha"] = args.alpha
    args.output_root.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_root / "comparisons.csv", index=False)
    metadata = {"arguments": {key: str(value) if isinstance(value, Path) else value
                               for key, value in vars(args).items()},
                "holm_family_size": len(results), "models": manifest,
                "interpretation": __doc__}
    with (args.output_root / "models.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    lines = ["Exploratory paired model comparisons within each sex.",
             f"Holm correction across {len(results)} tests; alpha={args.alpha:g}.",
             f"Differences are model A minus model B. Intervals are marginal {100 * (1 - args.alpha):g}% bootstrap CIs.",
             "Inference conditions on selected models, steps and saved CV predictions.",
             "Recording-level inference; training/selection uncertainty is not estimated.",
             "Not significant means insufficient evidence of a difference, not equivalence."]
    for sex in args.sex:
        for metric in args.metrics:
            subset = results[(results.sex == sex) & (results.metric == metric)]
            lines.append(f"\n{sex.upper()} - {metric.upper()}")
            for row in subset.itertuples():
                decision = f"significant, {row.higher_model} higher" if row.significant_holm else "not significant"
                lines.append(f"{row.model_a} vs {row.model_b}: delta={row.difference_a_minus_b:+.4f}, "
                             f"CI=[{row.ci_low:+.4f}, {row.ci_high:+.4f}], "
                             f"p={row.p_permutation:.5g}, p_Holm={row.p_holm:.5g}: {decision}")
    report = "\n".join(lines) + "\n"
    (args.output_root / "report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    return results


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sex", nargs="+", choices=("men", "women"), default=["men", "women"])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--metrics", nargs="+", choices=METRICS, default=["uar"])
    parser.add_argument("--n-repeats", type=positive_int, default=10)
    parser.add_argument("--n-boot", type=positive_int, default=10000)
    parser.add_argument("--n-perm", type=positive_int, default=10000)
    parser.add_argument("--alpha", type=float, default=.05)
    parser.add_argument("--seed", type=int, default=42, help="inference RNG seed; saved CV seeds remain 42+r")
    parser.add_argument("--batch-size", type=positive_int, default=256)
    parser.add_argument("--step-rule", choices=STEP_RULES, default="best_mean")
    parser.add_argument("--data-root", type=Path, default=Path("training_data"))
    parser.add_argument("--kan-root", type=Path, default=Path("results_kan_adam_repeated"))
    parser.add_argument("--mlp-root", type=Path, default=Path("results_mlp_adam_repeated"))
    parser.add_argument("--ml-root", type=Path, default=Path("results_ml_repeated"))
    parser.add_argument("--kan-summary", type=Path)
    parser.add_argument("--mlp-summary", type=Path)
    parser.add_argument("--ml-summary", type=Path, default=Path("results_ml_bootstrap/summary.csv"))
    parser.add_argument("--output-root", type=Path, default=Path("results_bootstrap_significance"))
    args = parser.parse_args(argv)
    args.kan_summary = args.kan_summary or args.kan_root / f"summary_{args.step_rule}.csv"
    args.mlp_summary = args.mlp_summary or Path("results_mlp_bootstrap") / f"summary_{args.step_rule}.csv"
    return args


if __name__ == "__main__":
    main(parse_args())
