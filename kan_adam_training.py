"""
Adam training of the best KAN configurations found by the nested cross-validation search
(kan_params_search.py, results in results_kan_params_nested).

Nested CV with the same 5 outer / 5 inner folds as the search: in each outer fold, the KAN
configuration selected (with LBFGS) for that outer fold is trained with Adam. The learning rate
and the number of steps are selected by the inner CV on the outer training part, then the model
is retrained on the whole outer training part and evaluated on the held-out outer test part.

The selected configurations are read from results_kan_params_nested/<sex>/nested_cv_summary_merged.pickle,
created by article_standalone_scripts/generate_nested_results_table.py (merges the search parts).
"""
import os
import pickle
from pathlib import Path
import random

import torch
import numpy as np
from kan import KAN

from sklearn.model_selection import  StratifiedKFold
from sklearn.preprocessing import MinMaxScaler

from src.customsmote import CustomSMOTE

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

RANDOM_SEED = 42 # You can choose any number you prefe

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

# only sexes with finished nested CV search, add "men" when it is done
SEXES = ["women"]
NESTED_SEARCH_RESULTS = Path(".", "results_kan_params_nested")
RESULTS_PATH = Path(".", "results_kan_adam_nested")
N_OUTER_SPLITS = 5
N_INNER_SPLITS = 5
N_STEPS = 500
lr_list = [0.1, 0.5, 0.01, 0.05, 0.001, 0.005]


def load_selected_configs(sex):
    """
    Load KAN configurations selected by the nested CV search, one per outer fold.
    """
    summary_file = NESTED_SEARCH_RESULTS.joinpath(sex, "nested_cv_summary_merged.pickle")
    if not summary_file.exists():
        raise FileNotFoundError(f"{summary_file} not found, run "
                                "article_standalone_scripts/generate_nested_results_table.py first")
    with open(summary_file, "rb") as input_file:
        summary = pickle.load(input_file)
    if len(summary) != N_OUTER_SPLITS:
        raise RuntimeError(f"{summary_file}: expected {N_OUTER_SPLITS} outer folds, got {len(summary)}")
    return summary


def train_and_evaluate(X_train, y_train, X_test, y_test, config, lr, steps):
    """
    Scale the data (fit on train only), resample the training part with SMOTE,
    train KAN with Adam and evaluate it on the test part.
    :return: PyKAN fit results (dict of per-step metrics)
    """
    # the metric functions read the global model and dataset
    global model, dataset  # pylint: disable=global-statement
    set_seed(RANDOM_SEED)

    # MinMaxScaling
    scaler = MinMaxScaler(feature_range=(-1, 1))
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    # KMeansSMOTE resampling. if 10x fails SMOTE resampling
    X_resampled, y_resampled = CustomSMOTE(random_state=RANDOM_SEED).fit_resample(X_train_scaled, y_train)

    # KAN dataset format, load it to device
    dataset = {
        "train_input": torch.from_numpy(X_resampled).type(torch_dtype).to(DEVICE),
        "train_label": torch.from_numpy(y_resampled).to(DEVICE),
        "test_input": torch.from_numpy(X_test_scaled).type(torch_dtype).to(DEVICE),
        "test_label": torch.from_numpy(y_test).to(DEVICE)
    }

    # create KAN model (copy of the width list, PyKAN modifies it in place)
    model = KAN(width=list(config["arch"]), grid=config["grid"], k=config["k"], seed=RANDOM_SEED,
                auto_save=False, save_act=True)
    # load model to device
    model.to(DEVICE)
    # train model
    return model.fit(dataset, opt="Adam", lr=lr, lamb=0.001, lamb_entropy=config["entropy"], steps=steps,
                     batch=-1, update_grid=False,
                     metrics=(
                         train_acc, train_uar, test_acc, test_tn, test_tp, test_fn,
                         test_fp, test_uar
                     ), reg_metric=config["regularization"],
                     loss_fn=torch.nn.CrossEntropyLoss(label_smoothing=config["smoothing"]))


def load_or_train(result_file, *args, **kwargs):
    """
    Load cached results if they exist, otherwise train and store them (allows resuming).
    """
    if result_file.exists():
        with open(result_file, "rb") as input_file:
            return pickle.load(input_file)
    results = train_and_evaluate(*args, **kwargs)
    result_file.parent.mkdir(parents=True, exist_ok=True)
    with open(result_file, "wb") as output_file:
        pickle.dump(results, output_file)
    return results


for sex in SEXES:
    datadir = datasets.joinpath(sex)
    # load dataset
    data = np.load(datadir.joinpath("datasets.npz"))
    X = data['X']
    y = data['y']

    selected_configs = load_selected_configs(sex)
    results_path = RESULTS_PATH.joinpath(sex)

    # the same outer and inner splits as in kan_params_search.py
    outer_skf = StratifiedKFold(n_splits=N_OUTER_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    outer_summary = []
    for outer_idx, (outer_train_index, outer_test_index) in enumerate(outer_skf.split(X, y)):
        X_outer_train, X_outer_test = X[outer_train_index], X[outer_test_index]
        y_outer_train, y_outer_test = y[outer_train_index], y[outer_test_index]
        outer_dir = results_path.joinpath(f"outer_{outer_idx + 1}")
        selected = selected_configs[outer_idx]
        config = {key: selected[key] for key in
                  ("settings", "arch", "grid", "k", "entropy", "smoothing", "regularization")}
        print(f"{sex}, outer fold {outer_idx + 1}/{N_OUTER_SPLITS}: {config['settings']} {config['arch']}")

        # inner CV - learning rate and steps selection on the outer training part only
        inner_skf = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True, random_state=RANDOM_SEED)
        inner_splits = list(inner_skf.split(X_outer_train, y_outer_train))

        best = {"inner_uar": -np.inf}
        for lr in lr_list:
            inner_uar_curves = []
            for inner_idx, (train_index, val_index) in enumerate(inner_splits):
                results = load_or_train(
                    outer_dir.joinpath("inner", f"lr{lr}", f"kan_res_{inner_idx + 1}.pickle"),
                    X_outer_train[train_index], y_outer_train[train_index],
                    X_outer_train[val_index], y_outer_train[val_index],
                    config, lr, N_STEPS)
                inner_uar_curves.append(np.asarray(results["test_uar"], dtype=float))

            # mean validation UAR per step; the number of steps is selected too
            mean_uar_curve = np.nanmean(np.stack(inner_uar_curves), axis=0)
            if np.all(np.isnan(mean_uar_curve)):
                print(f"    lr {lr}: training diverged, skipped")
                continue
            best_step_idx = int(np.nanargmax(mean_uar_curve))
            print(f"    lr {lr}: mean inner uar {mean_uar_curve[best_step_idx]:.4f} (step {best_step_idx + 1})")
            if mean_uar_curve[best_step_idx] > best["inner_uar"]:
                best = {"inner_uar": float(mean_uar_curve[best_step_idx]), "steps": best_step_idx + 1, "lr": lr}

        # retrain with the selected learning rate and steps on the whole outer training part
        # and evaluate it on the held-out outer test part
        outer_results = load_or_train(
            outer_dir.joinpath(f"outer_res_lr{best['lr']}_steps{best['steps']}.pickle"),
            X_outer_train, y_outer_train, X_outer_test, y_outer_test,
            config, best["lr"], best["steps"])
        best.update(config)
        best["lbfgs"] = {key: selected[key] for key in ("inner_uar", "steps", "outer_uar")}
        best["outer_uar"] = float(outer_results["test_uar"][-1])
        best["outer_acc"] = float(outer_results["test_acc"][-1])
        best["outer_results"] = outer_results
        with open(outer_dir.joinpath("best.pickle"), "wb") as output_file:
            pickle.dump(best, output_file)
        print(f"{sex}, outer fold {outer_idx + 1}: best lr {best['lr']} steps {best['steps']} "
              f"(inner uar {best['inner_uar']:.4f}) -> outer test uar {best['outer_uar']:.4f} "
              f"(LBFGS {best['lbfgs']['outer_uar']:.4f})")
        outer_summary.append(best)

    outer_uars = [fold["outer_uar"] for fold in outer_summary]
    outer_accs = [fold["outer_acc"] for fold in outer_summary]
    with open(results_path.joinpath("nested_cv_summary.pickle"), "wb") as output_file:
        pickle.dump(outer_summary, output_file)
    print(f"{sex}: nested CV uar {np.mean(outer_uars):.4f} +- {np.std(outer_uars):.4f}, "
          f"acc {np.mean(outer_accs):.4f} +- {np.std(outer_accs):.4f}")
