"""
Adam training of the best KAN configurations with 10x repeated stratified 10-fold CV.

KAN counterpart of ``mlp_adam_training.py``: the best KAN configuration (grid, k, entropy,
label smoothing, regularization metric, architecture) is taken from the LBFGS search
(``kan_params_search.py``, 10-fold CV results in ``results_kan_params``) and then trained with
Adam for all learning rates in ``lr_list``.

Layout of the searched results:
    results_kan_params/g<grid>_k<k>_entropy<e>_smoothing<s>_reg<reg>/<sex>/<arch>/kan_res_<fold>.pickle
    with <arch> e.g. 20_16_8_2 (inputs, hidden layer(s), outputs).

Selection criterion (``--criterion``):
    * mean_curve (default, as the pooled selection in mlp_adam_training.py): the per-step test
      UAR curves of the 10 folds are averaged and the config with the highest maximum of this
      mean curve wins (one common number of LBFGS steps for all folds).
    * per_fold_max (as in params_search_results.py): the mean over folds of the best UAR of
      every fold (each fold at its own best step).
Both selections are computed in one pass over the results and cached in
``<RESULTS_ROOT>/selection_<sex>.json``.

Repetition ``r`` of the CV uses seed ``RANDOM_SEED + r`` for the fold split,
SMOTE and the KAN initialization (repetition 0 = the former single 10-fold CV). Besides the usual
per-step metrics, the per-step test predictions and the test indices are stored, so that bootstrap
confidence intervals can be computed from the out-of-fold predictions (see ``src/repeated_cv.py``).
The final results are printed at the end and saved to ``<RESULTS_ROOT>/summary_<step rule>.csv``.

Results are stored in
    results_kan_adam_repeated/g<grid>_k<k>_entropy<e>_smoothing<s>_lr<lr>_reg<reg>/<sex>/<arch>/
        kan_res_r<repetition>_f<fold>.pickle
Already computed folds are loaded instead of re-trained, so the script can be resumed and re-run
with a different ``--step-rule`` only to re-evaluate.

Usage:
    python kan_adam_training.py
    python kan_adam_training.py --sex men --criterion per_fold_max --n-repeats 10 --step-rule best_mean
    python kan_adam_training.py --select-only          # only print the selected configs
"""
import argparse
import json
import os
import pickle
import re
from pathlib import Path
import random

import torch
import numpy as np
from kan import KAN
from tqdm import tqdm

from src.repeated_cv import STEP_RULES, evaluate, print_summary, repeated_prepared_folds

############## Functions used as metrics
def train_acc():
    """
    Train accuracy. That is how the PyKAN needs the metric functions.
    """
    return torch.mean((torch.argmax(model(dataset["train_input"]),
                                    dim=1) == dataset["train_label"]).float())

def train_uar():
    """
    Train UAR. That is how the PyKAN needs the metric functions.
    """
    predictions = torch.argmax(model(dataset["train_input"]), dim=1)
    labels = dataset["train_label"]
    # Calculate TP, TN, FP, FN
    tn = ((predictions == 0) & (labels == 0)).sum().float()
    tp = ((predictions == 1) & (labels == 1)).sum().float()
    fn = ((predictions == 0) & (labels == 1)).sum().float()
    fp = ((predictions == 1) & (labels == 0)).sum().float()

    # Calculate recall
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    uar = 0.5 * (recall + specificity)
    return uar

def test_acc():
    """
    Test accuracy. That is how the PyKAN needs the metric functions.
    """
    return torch.mean((torch.argmax(model(dataset["test_input"]),
                                    dim=1) == dataset["test_label"]).float())

def test_tp():
    """
    Recall for the test set. That is how the PyKAN needs the metric functions.
    """
    predictions = torch.argmax(model(dataset["test_input"]), dim=1)
    labels = dataset["test_label"]
    # Calculate TP, TN, FP, FN
    tp = ((predictions == 1) & (labels == 1)).sum().float()
    return tp

def test_tn():
    """
    Recall for the test set. That is how the PyKAN needs the metric functions.
    """
    predictions = torch.argmax(model(dataset["test_input"]), dim=1)
    labels = dataset["test_label"]
    # Calculate TP, TN, FP, FN
    tn = ((predictions == 0) & (labels == 0)).sum().float()
    return tn

def test_fp():
    """
    Specificity for the test. That is how the PyKAN needs the metric functions.
    """
    predictions = torch.argmax(model(dataset["test_input"]), dim=1)
    labels = dataset["test_label"]
    # Calculate TP, TN, FP, FN

    fp = ((predictions == 1) & (labels == 0)).sum().float()

    return fp

def test_fn():
    """
    Recall for the test set. That is how the PyKAN needs the metric functions.
    """
    predictions = torch.argmax(model(dataset["test_input"]), dim=1)
    labels = dataset["test_label"]
    # Calculate TP, TN, FP, FN
    fn = ((predictions == 0) & (labels == 1)).sum().float()

    # Calculate recall
    return fn

def test_uar():
    """
    UAR for the test set. That is how the PyKAN needs the metric functions.
    """
    predictions = torch.argmax(model(dataset["test_input"]), dim=1)
    labels = dataset["test_label"]
    # Calculate TP, TN, FP, FN
    tn = ((predictions == 0) & (labels == 0)).sum().float()
    tp = ((predictions == 1) & (labels == 1)).sum().float()
    fn = ((predictions == 0) & (labels == 1)).sum().float()
    fp = ((predictions == 1) & (labels == 0)).sum().float()

    # Calculate recall
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    uar = 0.5 * (recall + specificity)
    return uar

# per-step test predictions of the current fit, filled by the test_pred "metric"
TEST_PREDICTIONS = []

def test_pred():
    """
    Stores the test predictions of the current step. PyKAN only accepts scalar metrics,
    so the predictions are collected in TEST_PREDICTIONS and a dummy 0 is returned.
    """
    predictions = torch.argmax(model(dataset["test_input"]), dim=1)
    TEST_PREDICTIONS.append(predictions.cpu().numpy().astype(np.int8))
    return torch.tensor(0.)

###############
def set_seed(seed):
    """
    Function to set seed for reproducibility.
    :param seed:
    :return:
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
###############

RANDOM_SEED = 42 # You can choose any number you prefer
N_SPLITS = 10
STEPS = 500
RESULTS_ROOT = Path(".", "results_kan_adam_repeated")

# Set the CUBLAS_WORKSPACE_CONFIG environment variable
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

# since PyKAN 0.1.2 it is necessary to magically set torch default type to float64
# to avoid issues with matrix inversion during training with the LBFGS optimizer
torch.set_default_dtype(torch.float64)
torch_dtype = torch.get_default_dtype()

set_seed(RANDOM_SEED)

# path to training datasets
datasets = Path("", "training_data")
# select computational device -> changed to CPU as it is faster for small datasets (as SVD)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(DEVICE)
PARAMS_ROOT = Path(".", "results_kan_params")
N_SEARCH_SPLITS = 10
SETTING_PATTERN = re.compile(r"g(\d+)_k(\d+)_entropy([\d.]+)_smoothing([\d.]+)_reg(.+)")
CRITERIA = ("mean_curve", "per_fold_max")


################ selection of the best configuration
def config_from_dirs(setting, arch_dirname):
    """
    KAN configuration dictionary from the result directory names.
    :param setting: (str) e.g. "g5_k3_entropy0.1_smoothing0.2_regedge_forward_spline_n"
    :param arch_dirname: (str) e.g. "20_36_2"
    :return: (dict) grid, k, entropy, smoothing, reg, arch
    """
    grid, k, entropy, smoothing, reg = SETTING_PATTERN.fullmatch(setting).groups()
    return {"grid": int(grid), "k": int(k), "entropy": float(entropy),
            "smoothing": float(smoothing), "reg": reg,
            "arch": [int(width) for width in arch_dirname.split("_")]}


def compute_selections(sex, params_root):
    """
    Best configuration for every criterion in CRITERIA from the 10-fold CV search results.
    :return: (dict) criterion -> config dict + uar, steps, n_configs
    """
    setting_dirs = sorted(d for d in params_root.iterdir()
                          if SETTING_PATTERN.fullmatch(d.name) and d.joinpath(sex).is_dir())
    if not setting_dirs:
        raise FileNotFoundError(f"No KAN search results for {sex} in {params_root}.")
    best = {criterion: None for criterion in CRITERIA}
    n_configs = 0
    for setting_dir in tqdm(setting_dirs, desc=sex):
        for arch_dir in sorted(setting_dir.joinpath(sex).iterdir()):
            curves = []
            for res_file in arch_dir.glob("kan_res_*.pickle"):
                with open(res_file, "rb") as f:
                    curves.append(np.asarray(pickle.load(f)["test_uar"], dtype=float))
            if len(curves) != N_SEARCH_SPLITS:
                continue  # incomplete CV
            n_configs += 1
            n_steps = min(len(curve) for curve in curves)
            curves = np.array([curve[:n_steps] for curve in curves])
            mean_curve = np.nanmean(curves, axis=0)
            scores = {"mean_curve": (float(np.nanmax(mean_curve)),
                                     int(np.nanargmax(mean_curve)) + 1),
                      "per_fold_max": (float(np.mean(np.nanmax(curves, axis=1))),
                                       int(np.median(np.nanargmax(curves, axis=1))) + 1)}
            for criterion, (uar, steps) in scores.items():
                # strict ">" - ties are resolved by the sorted directory order
                if best[criterion] is None or uar > best[criterion]["uar"]:
                    best[criterion] = {**config_from_dirs(setting_dir.name, arch_dir.name),
                                       "uar": uar, "steps": steps}
    for criterion in CRITERIA:
        best[criterion]["n_configs"] = n_configs
    return best


def select_best(sex, criterion="mean_curve", params_root=PARAMS_ROOT):
    """
    Best KAN configuration from the LBFGS search (cached in <RESULTS_ROOT>/selection_<sex>.json).
    :param sex: (str) dataset name
    :param criterion: (str) one of CRITERIA
    :param params_root: (Path) results of kan_params_search.py
    :return: (dict) grid, k, entropy, smoothing, reg, arch, uar, steps, n_configs
    """
    cache = RESULTS_ROOT.joinpath(f"selection_{sex}.json")
    selections = None
    if cache.exists():
        with open(cache, encoding="utf-8") as f:
            selections = json.load(f)
        if selections.get("params_root") != str(params_root.resolve()):
            selections = None  # computed from different search results
    if selections is None:
        selections = compute_selections(sex, params_root)
        selections["params_root"] = str(params_root.resolve())
        RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(selections, f, indent=2)
    return selections[criterion]


lr_list=[0.1, 0.5, 0.01, 0.05, 0.001, 0.005]

# globals used by the PyKAN metric functions above
model = None
dataset = None


def train_kan(fold_dataset, best_dict, lr, seed):
    """
    Train one KAN with Adam on one fold.
    :param fold_dataset: (dict) PyKAN dataset dictionary
    :param best_dict: (dict) KAN configuration (arch, grid, k, entropy, smoothing, reg)
    :param lr: (float) learning rate
    :param seed: (int) KAN initialization seed
    :return: (dict) KAN.fit results + per-step test predictions ("test_pred", steps x n_test)
    """
    global model, dataset
    dataset = fold_dataset
    # create KAN model
    # copy - PyKAN converts the width list in place to [[n, 0], ...]
    model = KAN(width=list(best_dict["arch"]), grid=best_dict["grid"], k=best_dict["k"], seed=seed,
                auto_save=False, save_act=True)
    # load model to device
    model.to(DEVICE)
    TEST_PREDICTIONS.clear()
    # train model
    results = model.fit(dataset, opt="Adam", lr=lr, lamb=0.001, lamb_entropy=best_dict["entropy"],
                        steps=STEPS, batch=-1, update_grid=False,
                        metrics=(
                            train_acc, train_uar, test_acc, test_tn, test_tp, test_fn,
                            test_fp, test_uar, test_pred
                        ), reg_metric=best_dict["reg"],
                        loss_fn=torch.nn.CrossEntropyLoss(label_smoothing=best_dict["smoothing"]))
    results["test_pred"] = np.stack(TEST_PREDICTIONS)
    TEST_PREDICTIONS.clear()
    return results


def to_kan_dataset(fold):
    """Prepared numpy fold -> PyKAN dataset dictionary on DEVICE."""
    return {
        "train_input": torch.from_numpy(fold["X_train"]).type(torch_dtype).to(DEVICE),
        "train_label": torch.from_numpy(fold["y_train"]).long().to(DEVICE),
        "test_input": torch.from_numpy(fold["X_test"]).type(torch_dtype).to(DEVICE),
        "test_label": torch.from_numpy(fold["y_test"]).long().to(DEVICE)
    }


def available_sexes():
    """Dataset names (sub-directories of training_data), e.g. ['men', 'women']."""
    return sorted(d.name for d in datasets.iterdir() if d.joinpath("datasets.npz").is_file())


def main(sexes=None, criterion="mean_curve", select_only=False, n_repeats=10,
         step_rule="best_mean", n_boot=2000, params_root=PARAMS_ROOT):
    """
    Select the best KAN of the LBFGS search for every dataset, train it with Adam for all
    learning rates in repeated stratified CV and evaluate it with bootstrap confidence intervals.
    """
    sexes = sexes or available_sexes()
    best_configs = {sex: select_best(sex, criterion, params_root) for sex in sexes}
    for sex, best in best_configs.items():
        print(f"BEST {sex} ({criterion}): {best}")
    if select_only:
        return

    evaluations = {}
    for sex, best_dict in best_configs.items():
        # load dataset
        data = np.load(datasets.joinpath(sex, "datasets.npz"))
        X = data['X']
        y = data['y']
        folds = repeated_prepared_folds(X, y, n_repeats=n_repeats, n_splits=N_SPLITS,
                                        seed=RANDOM_SEED)

        str_arch = "_".join(str(a) for a in best_dict["arch"])
        for lrs in lr_list:
            setting = (f"g{best_dict['grid']}_k{best_dict['k']}_entropy{best_dict['entropy']}"
                       f"_smoothing{best_dict['smoothing']}_lr{lrs}_reg{best_dict['reg']}")
            # path where to store results
            result_dir = RESULTS_ROOT.joinpath(setting, sex, str_arch)
            result_dir.mkdir(parents=True, exist_ok=True)
            print(f"evaluating best {sex}: {setting}")

            runs = []
            for rep, idx, fold in folds:
                result_file = result_dir.joinpath(f"kan_res_r{rep + 1}_f{idx + 1}.pickle")
                if result_file.exists():
                    with open(result_file, "rb") as input_file:
                        runs.append(pickle.load(input_file))
                    continue

                results = train_kan(to_kan_dataset(fold), best_dict, lrs, seed=RANDOM_SEED + rep)
                results.update({"rep": rep, "fold": idx, "test_index": fold["test_index"]})
                results["config"] = {**best_dict,
                                     "search_lbfgs_steps": best_dict["steps"],
                                     "sex": sex, "repetition": rep + 1, "fold": idx + 1,
                                     "optimizer": "Adam", "lr": lrs, "steps": STEPS,
                                     "seed": RANDOM_SEED + rep, "criterion": criterion}
                print(f"{sex} lr {lrs} repetition {rep + 1} fold {idx + 1}: "
                      f"final test uar {results['test_uar'][-1]:.4f}, "
                      f"best test uar {np.max(results['test_uar']):.4f} "
                      f"(step {np.argmax(results['test_uar']) + 1})")
                # dump results
                with open(result_file, "wb") as output_file:
                    pickle.dump(results, output_file)
                runs.append(results)

            evaluations[(sex, setting)] = evaluate(runs, y, rule=step_rule, n_boot=n_boot,
                                                   seed=RANDOM_SEED)

    summary = print_summary(evaluations, f"KAN Adam - {n_repeats}x repeated stratified "
                                         f"{N_SPLITS}-fold CV, step rule: {step_rule}, "
                                         f"{n_boot} bootstrap resamples")
    summary.to_csv(RESULTS_ROOT.joinpath(f"summary_{step_rule}.csv"), index=False)


def parse_args():
    """Command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--sex", nargs="+", choices=available_sexes(), default=None,
                        help="dataset(s) to evaluate (default: all)")
    parser.add_argument("--criterion", choices=CRITERIA, default="mean_curve",
                        help="how to pick the best config from results_kan_params")
    parser.add_argument("--params-root", type=Path, default=PARAMS_ROOT,
                        help="results of kan_params_search.py")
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
    main(args.sex, args.criterion, args.select_only, args.n_repeats, args.step_rule,
         args.n_boot, args.params_root)
