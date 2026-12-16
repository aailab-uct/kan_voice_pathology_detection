"""
MLP counterpart of ``kan_adam_training.py``.

The best MLP configuration (label smoothing, activation, architecture) is taken from the
nested cross-validation results in ``results_mlp_nested`` and the model is then re-trained
with the Adam optimizer in exactly the same way as the best KANs in ``kan_adam_training.py``:
    * same datasets, 10x repeated StratifiedKFold with 10 folds (shuffle, repetition r uses
      seed 42 + r for the split, SMOTE and the MLP initialization; repetition 0 = the former
      single 10-fold CV), MinMax scaling to (-1, 1) and CustomSMOTE on the training folds
      (shared ``src/prepared_folds.py`` and ``src/repeated_cv.py``),
    * float64, full-batch Adam, 500 steps, the same learning rate grid,
    * CrossEntropyLoss with the selected label smoothing,
    * per-step metrics stored in the same pickle format as ``KAN.fit`` (train_loss and
      test_loss as sqrt of the loss, reg, train_acc, train_uar, test_acc, test_tn,
      test_tp, test_fn, test_fp, test_uar) plus a ``config`` metadata entry.
      As in ``KAN.fit(opt="Adam")``, train_loss is the loss of the forward pass used for
      the update (before the step), test_loss and all metrics are evaluated after the step.
      Additionally the per-step test predictions ("test_pred") and the test indices are
      stored, which are needed for the bootstrap confidence intervals.
    * at the end the results of all learning rates are evaluated (fold-level mean/std,
      pooled out-of-fold estimate with bootstrap CI, see ``src/repeated_cv.py``), printed
      and saved to ``results_mlp_adam_repeated/summary_<step rule>.csv``.

The MLP has no weight regularization (as in the nested search), so ``reg`` is always 0.

Selection of the best configuration (``--selection``):
    * pooled (default): for every (smoothing, activation, architecture) the inner-CV UAR
      curves of all outer folds are averaged (5 outer x 5 inner runs) and the config with
      the highest max-over-epochs mean UAR wins. Only inner validation data are used, so
      the choice is not biased by the outer test folds. The result is cached in
      ``results_mlp_adam/selection_<sex>.json`` (loading the inner pickles takes a while).
    * inner: the outer-fold winner (``nested_cv_summary.pickle``) with the highest inner UAR.
    * outer: the outer-fold winner with the highest outer UAR (optimistic, uses test data).

Architectures follow the convention of the nested search: [n_inputs, hidden_1, (hidden_2)],
the 2-unit output layer is appended implicitly.

Results are stored in
    results_mlp_adam_repeated/<act>_smoothing<s>_lr<lr>/<sex>/<arch>/mlp_res_r<repetition>_f<fold>.pickle
Already computed folds are loaded instead of re-trained, so the script can be resumed and re-run
with a different ``--step-rule`` only to re-evaluate.

Usage:
    python mlp_adam_training.py                        # all datasets, pooled selection
    python mlp_adam_training.py --sex men --selection inner
    python mlp_adam_training.py --n-repeats 10 --step-rule best_mean --n-boot 2000
    python mlp_adam_training.py --select-only          # only print the selected configs
"""
import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

# sets float64 as default dtype and the default device, same as kan_adam_training.py
from mlp_lbfgs_pipeline import DATASETS, DEVICE, N_SPLITS, RANDOM_SEED, available_sexes, \
    confusion, set_seed, to_torch_dataset, uar
from src.repeated_cv import STEP_RULES, evaluate, print_summary, repeated_prepared_folds

NESTED_ROOT = Path(".", "results_mlp_nested")
SELECTION_ROOT = Path(".", "results_mlp_adam")  # cache of the pooled selection
RESULTS_ROOT = Path(".", "results_mlp_adam_repeated")
STEPS = 500
LR_LIST = [0.1, 0.5, 0.01, 0.05, 0.001, 0.005]  # same as kan_adam_training.py


def make_activation(name):
    """
    Activation module from the name used in results_mlp_nested.
    :param name: (str) e.g. "gelu", "swish", "leakyrelu0.05"
    :return: (nn.Module)
    """
    if name.startswith("leakyrelu"):
        return nn.LeakyReLU(negative_slope=float(name[len("leakyrelu"):]))
    activations = {"gelu": nn.GELU, "swish": nn.SiLU, "relu": nn.ReLU,
                   "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}
    return activations[name]()


class MLP(nn.Module):
    """
    MLP as in the nested search: Linear + activation for every pair in ``layer_sizes``,
    followed by a Linear layer to 2 logits.
    """
    def __init__(self, layer_sizes, activation):
        super().__init__()
        layers = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            layers.append(make_activation(activation))
        layers.append(nn.Linear(layer_sizes[-1], 2))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        """Forward pass, returns (N, 2) logits."""
        return self.network(x)

    def predict(self, x):
        """Predicted class labels (0/1)."""
        return torch.argmax(self(x), dim=1)


################ selection of the best configuration
def pooled_selection(sex):
    """
    Best config from inner-CV results pooled over all outer folds.
    :param sex: (str) dataset name
    :return: (dict) smoothing, activation, arch, epochs, inner_uar
    """
    cache = SELECTION_ROOT.joinpath(f"selection_{sex}.json")
    if cache.exists():
        with open(cache, encoding="utf-8") as f:
            return json.load(f)

    outer_dirs = sorted(d for d in NESTED_ROOT.joinpath(sex).iterdir() if d.is_dir())
    curves = defaultdict(list)    # (smoothing, act, arch) -> list of inner UAR curves
    outer_seen = defaultdict(set)
    for outer_dir in outer_dirs:
        arch_dirs = list(outer_dir.glob("inner/smoothing*/*/*"))
        for arch_dir in tqdm(arch_dirs, desc=f"{sex} {outer_dir.name}"):
            key = (arch_dir.parent.parent.name, arch_dir.parent.name, arch_dir.name)
            for res_file in arch_dir.glob("mlp_res_*.pickle"):
                with open(res_file, "rb") as f:
                    curves[key].append(np.asarray(pickle.load(f)["uar"], dtype=float))
            outer_seen[key].add(outer_dir.name)

    best = None
    for key, key_curves in curves.items():
        if len(outer_seen[key]) != len(outer_dirs):
            continue  # evaluate only configs present in every outer fold
        n_epochs = min(len(c) for c in key_curves)
        mean_curve = np.mean([c[:n_epochs] for c in key_curves], axis=0)
        score = float(np.max(mean_curve))
        if best is None or score > best["inner_uar"]:
            smoothing, activation, arch = key
            best = {"smoothing": float(smoothing[len("smoothing"):]),
                    "activation": activation,
                    "arch": [int(a) for a in arch.split("_")],
                    "epochs": int(np.argmax(mean_curve)) + 1,
                    "inner_uar": score,
                    "n_runs": len(key_curves)}

    SELECTION_ROOT.mkdir(parents=True, exist_ok=True)
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)
    return best


def summary_selection(sex, criterion):
    """
    Best outer-fold winner from nested_cv_summary.pickle.
    :param sex: (str) dataset name
    :param criterion: (str) "inner_uar" or "outer_uar"
    :return: (dict) smoothing, activation, arch, epochs, inner_uar, outer_uar
    """
    with open(NESTED_ROOT.joinpath(sex, "nested_cv_summary.pickle"), "rb") as f:
        summary = pickle.load(f)
    best = max(summary, key=lambda r: r[criterion])
    return {key: best[key] for key in ("smoothing", "activation", "arch", "epochs",
                                       "inner_uar", "outer_uar")}


def select_best(sex, selection):
    """Dispatch to the selected strategy."""
    if selection == "pooled":
        return pooled_selection(sex)
    return summary_selection(sex, f"{selection}_uar")


################ training
def fit(model, dataset, lr, smoothing, steps=STEPS):
    """
    Full-batch Adam training mimicking ``KAN.fit(opt="Adam", batch=-1, lamb=0)``.
    :return: (dict) results in the same format as KAN.fit with the metrics of kan_adam_training.py
             + per-step test predictions ("test_pred", steps x n_test)
    """
    loss_fn = nn.CrossEntropyLoss(label_smoothing=smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    x_train, y_train = dataset["train_input"], dataset["train_label"]
    x_test, y_test = dataset["test_input"], dataset["test_label"]

    results = {key: [] for key in ("train_loss", "test_loss", "reg",
                                   "train_acc", "train_uar", "test_acc", "test_tn",
                                   "test_tp", "test_fn", "test_fp", "test_uar",
                                   "test_pred")}
    for _ in range(steps):
        model.train()
        train_loss = loss_fn(model(x_train), y_train)
        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            test_logits = model(x_test)
            test_loss = loss_fn(test_logits, y_test)
            results["test_pred"].append(
                torch.argmax(test_logits, dim=1).cpu().numpy().astype(np.int8))
        tr_tn, tr_tp, tr_fn, tr_fp = confusion(model, x_train, y_train)
        te_tn, te_tp, te_fn, te_fp = confusion(model, x_test, y_test)
        results["train_acc"].append(((tr_tn + tr_tp) / len(y_train)).item())
        results["train_uar"].append(uar(tr_tn, tr_tp, tr_fn, tr_fp).item())
        results["test_acc"].append(((te_tn + te_tp) / len(y_test)).item())
        results["test_tn"].append(te_tn.item())
        results["test_tp"].append(te_tp.item())
        results["test_fn"].append(te_fn.item())
        results["test_fp"].append(te_fp.item())
        results["test_uar"].append(uar(te_tn, te_tp, te_fn, te_fp).item())
        # PyKAN stores sqrt of the loss - keep the same convention
        results["train_loss"].append(torch.sqrt(train_loss).detach().cpu().numpy())
        results["test_loss"].append(torch.sqrt(test_loss).cpu().numpy())
        results["reg"].append(np.array(0.0))
    results["test_pred"] = np.stack(results["test_pred"])
    return results


def main(sexes=None, selection="pooled", select_only=False, n_repeats=10,
         step_rule="best_mean", n_boot=2000):
    """
    Select the best nested-CV MLP for every dataset, train it with Adam for all learning
    rates in repeated stratified CV and evaluate it with bootstrap confidence intervals.
    """
    sexes = sexes or available_sexes()
    best_configs = {sex: select_best(sex, selection) for sex in sexes}
    for sex, best in best_configs.items():
        print(f"BEST {sex} ({selection}): {best}")
    if select_only:
        return

    print(f"The {DEVICE} will be used for the computation..")
    evaluations = {}
    for sex, best in best_configs.items():
        data = np.load(DATASETS.joinpath(sex, "datasets.npz"))
        X, y = data["X"], data["y"]
        folds = repeated_prepared_folds(X, y, n_repeats=n_repeats, n_splits=N_SPLITS,
                                        seed=RANDOM_SEED)
        arch, activation, smoothing = best["arch"], best["activation"], best["smoothing"]
        str_arch = "_".join(str(a) for a in arch)
        for lr in LR_LIST:
            setting = f"{activation}_smoothing{smoothing}_lr{lr}"
            result_dir = RESULTS_ROOT.joinpath(setting, sex, str_arch)
            result_dir.mkdir(parents=True, exist_ok=True)
            print(f"evaluating best {sex}: {activation}, smoothing {smoothing}, {arch}, lr {lr}")

            runs = []
            for rep, idx, fold in folds:
                result_file = result_dir.joinpath(f"mlp_res_r{rep + 1}_f{idx + 1}.pickle")
                if result_file.exists():
                    with open(result_file, "rb") as input_file:
                        runs.append(pickle.load(input_file))
                    continue

                set_seed(RANDOM_SEED + rep)
                model = MLP(arch, activation).to(DEVICE)
                results = fit(model, to_torch_dataset(fold), lr, smoothing)
                results.update({"rep": rep, "fold": idx, "test_index": fold["test_index"]})
                results["config"] = {"sex": sex, "repetition": rep + 1, "fold": idx + 1,
                                     "optimizer": "Adam", "lr": lr, "steps": STEPS,
                                     "seed": RANDOM_SEED + rep, "selection": selection, **best}
                print(f"{sex} lr {lr} repetition {rep + 1} fold {idx + 1}: "
                      f"final test uar {results['test_uar'][-1]:.4f}, "
                      f"best test uar {np.max(results['test_uar']):.4f} "
                      f"(step {np.argmax(results['test_uar']) + 1})")
                with open(result_file, "wb") as output_file:
                    pickle.dump(results, output_file)
                runs.append(results)

            evaluations[(sex, setting)] = evaluate(runs, y, rule=step_rule, n_boot=n_boot,
                                                   seed=RANDOM_SEED)

    summary = print_summary(evaluations, f"MLP Adam - {n_repeats}x repeated stratified "
                                         f"{N_SPLITS}-fold CV, step rule: {step_rule}, "
                                         f"{n_boot} bootstrap resamples")
    summary.to_csv(RESULTS_ROOT.joinpath(f"summary_{step_rule}.csv"), index=False)


def parse_args():
    """Command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--sex", nargs="+", choices=available_sexes(), default=None,
                        help="dataset(s) to evaluate (default: all)")
    parser.add_argument("--selection", choices=["pooled", "inner", "outer"], default="pooled",
                        help="how to pick the best config from results_mlp_nested")
    parser.add_argument("--select-only", action="store_true",
                        help="only print the selected configurations")
    parser.add_argument("--n-repeats", type=int, default=10,
                        help="number of repetitions of the stratified 10-fold CV")
    parser.add_argument("--step-rule", choices=STEP_RULES, default="best_mean",
                        help="which training step is evaluated (see src/repeated_cv.py)")
    parser.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args.sex, args.selection, args.select_only, args.n_repeats, args.step_rule, args.n_boot)
