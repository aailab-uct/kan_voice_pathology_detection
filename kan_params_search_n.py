"""
KAN hyperparameter and architecture search script using nested cross-validation
(5-fold outer CV for performance estimation, 5-fold inner CV for model selection).
"""
import os
import pickle
from pathlib import Path
from itertools import product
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



RANDOM_SEED = 42 # You can choose any number you prefer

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
evaluated_ks = [3, 4, 5]
evaluated_grids = [5, 6, 7, 8]
evaluated_entropy = [0.01, 0.1, 1.0]
#evaluated_smoothing = [0.0, 0.1]
evaluated_smoothing = [0.0, 0.1, 0.2]
regularization_part = ['edge_forward_spline_n']
                       #'edge_forward_sum']
                       #'edge_forward_spline_u']

N_OUTER_SPLITS = 5
N_INNER_SPLITS = 5
N_STEPS = 5


def define_kan_archs(input_size):
    """
    Define the evaluated KAN architectures for the given number of input features.
    :param input_size: number of input features
    :return: list of KAN widths
    """
    steps = list(np.linspace(0, 2, 11))
    archs = []
    for first in steps:
        first_layer = input_size * 2 - int(first * input_size)
        if first_layer > 0:
            archs.append([input_size, first_layer, 2])
            for second in steps:
                second_layer = input_size * 2 - int(second * input_size)
                if first_layer >= second_layer > 0:
                    archs.append([input_size, first_layer, second_layer, 2])
    return archs


def arch_to_str(arch):
    """
    Convert KAN width list to a directory name, e.g. [20, 36, 2] -> 20_36_2.
    """
    return "_".join(str(width) for width in arch)


def train_and_evaluate(X_train, y_train, X_test, y_test, arch, grid, k, entropy,
                       smoothing, regularization, steps):
    """
    Scale the data (fit on train only), resample the training part with SMOTE,
    train KAN and evaluate it on the test part.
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
    X_resampled, y_resampled = CustomSMOTE(random_state=RANDOM_SEED).fit_resample(X_train_scaled,
                                                                                    y_train)

    # KAN dataset format, load it to device
    dataset = {
        "train_input": torch.from_numpy(X_resampled).type(torch_dtype).to(DEVICE),
        "train_label": torch.from_numpy(y_resampled).to(DEVICE),
        "test_input": torch.from_numpy(X_test_scaled).type(torch_dtype).to(DEVICE),
        "test_label": torch.from_numpy(y_test).to(DEVICE)
    }

    # create KAN model
    model = KAN(width=arch, grid=grid, k=k, seed=RANDOM_SEED,
                auto_save=False, save_act=True)
    # load model to device
    model.to(DEVICE)
    # train model
    #print(dataset["train_input"].shape, dataset["test_input"].shape)
    return model.fit(dataset, opt="LBFGS", lamb=0.001, lamb_entropy=entropy, steps=steps,
                     batch=-1, update_grid=False,
                     metrics=(
                         train_acc, train_uar, test_acc, test_tn,
                         test_tp, test_fn, test_fp, test_uar
                     ), loss_fn=torch.nn.CrossEntropyLoss(label_smoothing=smoothing),
                     reg_metric=regularization)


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


settings_set = list(product(
    regularization_part, evaluated_entropy, evaluated_smoothing, evaluated_ks, evaluated_grids
))

for datadir in datasets.iterdir():
    sex = datadir.stem
    # load dataset
    data = np.load(datadir.joinpath("datasets.npz"))
    X = data['X']
    y = data['y']

    # path where to store results
    results_path = Path(".", "results_kan_params_nested", sex)
    # define KAN architectures based on the number of features
    kan_archs = define_kan_archs(X.shape[1])

    outer_skf = StratifiedKFold(n_splits=N_OUTER_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    outer_summary = []
    for outer_idx, (outer_train_index, outer_test_index) in enumerate(outer_skf.split(X, y)):
        X_outer_train, X_outer_test = X[outer_train_index], X[outer_test_index]
        y_outer_train, y_outer_test = y[outer_train_index], y[outer_test_index]
        outer_dir = results_path.joinpath(f"outer_{outer_idx + 1}")

        # inner CV - hyperparameter and architecture selection on the outer training part only
        inner_skf = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True,
                                    random_state=RANDOM_SEED)
        inner_splits = list(inner_skf.split(X_outer_train, y_outer_train))

        best = {"inner_uar": -np.inf}
        for regularization, entropy, smoothing, k, grid in settings_set:
            settings_name = (f"g{grid}_k{k}_entropy{entropy}_smoothing{smoothing}"
                             f"_reg{regularization}")
            for arch in kan_archs:
                print(f"sex {sex}, outer fold {outer_idx + 1}/{N_OUTER_SPLITS}: "
                      f"evaluating {settings_name} {str(arch)}")
                result_dir = outer_dir.joinpath("inner", settings_name, arch_to_str(arch))
                inner_uar_curves = []
                for inner_idx, (train_index, val_index) in enumerate(inner_splits):
                    results = load_or_train(
                        result_dir.joinpath(f"kan_res_{inner_idx + 1}.pickle"),
                        X_outer_train[train_index], y_outer_train[train_index],
                        X_outer_train[val_index], y_outer_train[val_index],
                        arch, grid, k, entropy, smoothing, regularization, N_STEPS)
                    inner_uar_curves.append(np.asarray(results["test_uar"], dtype=float))

                # mean validation UAR per training step; the number of steps is selected too
                mean_uar_curve = np.nanmean(np.stack(inner_uar_curves), axis=0)
                best_step_idx = int(np.nanargmax(mean_uar_curve))
                if mean_uar_curve[best_step_idx] > best["inner_uar"]:
                    best = {
                        "inner_uar": float(mean_uar_curve[best_step_idx]),
                        "steps": best_step_idx + 1,
                        "settings": settings_name,
                        "arch": arch,
                        "grid": grid,
                        "k": k,
                        "entropy": entropy,
                        "smoothing": smoothing,
                        "regularization": regularization,
                    }

        # retrain the selected configuration on the whole outer training part
        # and evaluate it on the held-out outer test part
        #print(f"sex {sex}, outer fold {outer_idx + 1}: best {best['settings']} {best['arch']} "
        #      f"steps {best['steps']} (inner uar {best['inner_uar']:.4f})")
        outer_results = load_or_train(
            outer_dir.joinpath(f"outer_res_{best['settings']}_{arch_to_str(best['arch'])}"
                               f"_steps{best['steps']}.pickle"),
            X_outer_train, y_outer_train, X_outer_test, y_outer_test,
            best["arch"], best["grid"], best["k"], best["entropy"], best["smoothing"],
            best["regularization"], best["steps"])
        best["outer_uar"] = float(outer_results["test_uar"][-1])
        best["outer_acc"] = float(outer_results["test_acc"][-1])
        best["outer_results"] = outer_results
        with open(outer_dir.joinpath("best.pickle"), "wb") as output_file:
            pickle.dump(best, output_file)
        #print(f"sex {sex}, outer fold {outer_idx + 1}: outer test uar {best['outer_uar']:.4f}, "
        #      f"acc {best['outer_acc']:.4f}")
        outer_summary.append(best)

    outer_uars = [fold["outer_uar"] for fold in outer_summary]
    outer_accs = [fold["outer_acc"] for fold in outer_summary]
    with open(results_path.joinpath("nested_cv_summary.pickle"), "wb") as output_file:
        pickle.dump(outer_summary, output_file)
    print(f"sex {sex}: nested CV uar {np.mean(outer_uars):.4f} +- {np.std(outer_uars):.4f}, "
          f"acc {np.mean(outer_accs):.4f} +- {np.std(outer_accs):.4f}")
