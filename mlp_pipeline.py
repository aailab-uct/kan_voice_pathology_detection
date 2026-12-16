"""
This script performs architecture search and evaluation for a Multilayer Perceptron (MLP) model on multiple datasets
using nested cross-validation (5-fold outer CV for performance estimation, 5-fold inner CV for selection
of the label smoothing, the activation function, the architecture and the number of training epochs).
It includes functions for setting seeds for reproducibility, defining the MLP model, training and evaluating the model,
and a main function to orchestrate the entire process.
"""
import pickle
from itertools import product
from pathlib import Path
import random
import numpy as np
import torch
from tqdm import tqdm
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix

from src.customsmote import CustomSMOTE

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
set_seed(RANDOM_SEED)

# select computational device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"The {DEVICE} will be used for the computation..")
torch.set_default_dtype(torch.float32)

# Evaluated activation functions of the hidden layers (name -> module factory)
ACTIVATIONS = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "swish": nn.SiLU,  # swish with beta = 1
    "sigmoid": nn.Sigmoid,
    "leakyrelu0.005": lambda: nn.LeakyReLU(negative_slope=0.005),
    "leakyrelu0.01": lambda: nn.LeakyReLU(negative_slope=0.01),
    "leakyrelu0.05": lambda: nn.LeakyReLU(negative_slope=0.05),
    "leakyrelu0.1": lambda: nn.LeakyReLU(negative_slope=0.1),
}


# Define the MLP model
class MLP(nn.Module):
    """
    Multilayer Perceptron (MLP) neural network model.
    """
    def __init__(self, layer_sizes, activation="tanh"):
        """
        Initialize the MLP model.
        :param layer_sizes: (list of int) List containing the number of neurons in each layer.
        :param activation: (str) Name of the hidden layers activation function (key of ACTIVATIONS).
        """
        super().__init__()
        layers = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            layers.append(ACTIVATIONS[activation]())
        layers.append(nn.Linear(layer_sizes[-1], 2))  # Two output neuron
        #layers.append(nn.Softmax(dim=1))
        #layers.append(nn.Linear(layer_sizes[-1], 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass through the MLP model.
        :param x: (torch.Tensor) The input tensor to the model.
        :returns: (torch.Tensor) The output tensor from the model.
        """
        return self.network(x)


def train_and_evaluate(model, train_loader, val_loader, epochs, device, label_smoothing=0.0,
                       make_optimizer=optim.LBFGS):
    """
    Train and evaluate the MLP model.
    :param model: (nn.Module) The MLP model to train.
    :param train_loader: (DataLoader) The DataLoader for the training set.
    :param val_loader: (DataLoader) The DataLoader for the validation set.
    :param epochs: (int) The number of epochs to train the model.
    :param device: (torch.device) The device to use for training.
    :param label_smoothing: (float) Label smoothing of the cross-entropy loss.
    :param make_optimizer: (callable) Creates the optimizer from model parameters (default LBFGS).
    :returns: (dict) A dictionary containing the evaluation metrics
    """
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = make_optimizer(model.parameters())
    metrics = {"tp": [],
               "tn": [],
               "fp": [],
               "fn": [],
               "uar": []}
    loss_values = []
    for _ in range(epochs):
        # Training phase
        model.train()

        def closure():
            optimizer.zero_grad()
            outputs = model(train_loader.dataset.tensors[0].to(device))
            loss = criterion(outputs.squeeze(), train_loader.dataset.tensors[1].to(device))
            loss.backward()
            return loss

        loss = optimizer.step(closure)
        loss_values.append(loss.cpu().detach().numpy())

        # Validation phase
        model.eval()
        val_predictions = []
        val_targets = []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                outputs = model(batch_x.to(device)).squeeze()
                predictions = torch.argmax(outputs, dim=1)
                #predictions = torch.sigmoid(outputs) > 0.5
                val_predictions.extend(predictions.cpu().numpy())
                val_targets.extend(batch_y.cpu().numpy())

        conf_matrix = confusion_matrix(val_targets, val_predictions)
        tn, fp, fn, tp = conf_matrix.ravel()
        uar = 0.5 * (tp / (tp + fn) + tn / (tn + fp))
        metrics["tp"].append(tp)
        metrics["tn"].append(tn)
        metrics["fp"].append(fp)
        metrics["fn"].append(fn)
        metrics["uar"].append(uar)
    metrics["loss"] = loss_values
    return metrics


N_OUTER_SPLITS = 5
N_INNER_SPLITS = 5
N_EPOCHS = 500
# label smoothing values of the cross-entropy loss, same as in kan_params_search.py
EVALUATED_SMOOTHING = [0.0, 0.1, 0.2]


def define_mlp_archs(input_size):
    """
    Define the evaluated MLP architectures for the given number of input features.
    :param input_size: (int) number of input features
    :returns: (list of list of int) evaluated layer sizes
    """
    steps = list(np.linspace(0, 2, 21))
    mlp_archs = []
    for first in steps:
        first_layer = input_size * 2 - int(first * input_size)
        if first_layer > 0:
            mlp_archs.append([input_size, first_layer])
        for second in steps:
            second_layer = input_size * 2 - int(second * input_size)
            if first_layer >= second_layer > 0:
                mlp_archs.append([input_size, first_layer, second_layer])
    return mlp_archs


def arch_to_str(arch):
    """
    Convert MLP layer sizes to a directory name, e.g. [20, 36] -> 20_36.
    """
    return "_".join(str(width) for width in arch)


def fit_and_evaluate(X_train, y_train, X_test, y_test, arch, epochs, smoothing, activation,
                     make_optimizer=optim.LBFGS):
    """
    Scale the data (fit on train only), resample the training part with SMOTE,
    train the MLP and evaluate it on the test part.
    :returns: (dict) per-epoch evaluation metrics on the test part
    """
    # MinMaxScaling
    scaler = MinMaxScaler(feature_range=(-1, 1))
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # KMeansSMOTE resampling. if 10x fails SMOTE resampling
    X_resampled, y_resampled = CustomSMOTE(random_state=RANDOM_SEED).fit_resample(X_train_scaled, y_train)

    # Create DataLoader for training and validation sets
    train_dataset = TensorDataset(torch.from_numpy(X_resampled).to(DEVICE),
                                  torch.from_numpy(y_resampled).type(torch.long).to(DEVICE))
    val_dataset = TensorDataset(torch.from_numpy(X_test_scaled).to(DEVICE),
                                torch.from_numpy(y_test).type(torch.long).to(DEVICE))

    train_loader = DataLoader(train_dataset, batch_size=len(y_resampled), shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=len(y_test), shuffle=False)
    # create model, seed is set for each run so that resumed runs are reproducible
    set_seed(RANDOM_SEED)
    model = MLP(arch, activation).to(DEVICE)
    return train_and_evaluate(model, train_loader, val_loader, epochs=epochs, device=DEVICE,
                              label_smoothing=smoothing, make_optimizer=make_optimizer)


def load_or_train(result_file, *args, **kwargs):
    """
    Load cached results if they exist, otherwise train and store them (allows resuming).
    """
    if result_file.exists():
        with open(result_file, "rb") as input_file:
            return pickle.load(input_file)
    results = fit_and_evaluate(*args, **kwargs)
    result_file.parent.mkdir(parents=True, exist_ok=True)
    with open(result_file, "wb") as output_file:
        pickle.dump(results, output_file)
    return results


def main():
    """
    Main function to perform MLP architecture search and evaluation on datasets
    using nested cross-validation.
    """
    datasets = Path("", "training_data")
    for datadir in datasets.iterdir():
        sex = datadir.stem
        print(f"evaluating {sex}")
        if sex == "men":
            continue
        # load dataset
        data = np.load(datadir.joinpath("datasets.npz"))
        X=data['X']
        y=data['y']

        # path where to store results
        results_path = Path(".", "results_mlp_nested", sex)
        results_path.mkdir(parents=True, exist_ok=True)
        # define MLP architectures based on the number of features
        mlp_archs = define_mlp_archs(X.shape[1])
        print(mlp_archs)

        outer_skf = StratifiedKFold(n_splits=N_OUTER_SPLITS, shuffle=True, random_state=RANDOM_SEED)
        outer_summary = []
        for outer_idx, (outer_train_index, outer_test_index) in enumerate(outer_skf.split(X, y)):
            X_outer_train, X_outer_test = X[outer_train_index], X[outer_test_index]
            y_outer_train, y_outer_test = y[outer_train_index], y[outer_test_index]
            outer_dir = results_path.joinpath(f"outer_{outer_idx + 1}")

            # inner CV - label smoothing, activation function, architecture and epochs selection
            # on the outer training part only
            inner_skf = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True, random_state=RANDOM_SEED)
            inner_splits = list(inner_skf.split(X_outer_train, y_outer_train))

            best = {"inner_uar": -np.inf}
            for smoothing, activation, arch in product(EVALUATED_SMOOTHING, ACTIVATIONS, mlp_archs):
                print(f"{sex}, outer fold {outer_idx + 1}/{N_OUTER_SPLITS}: "
                      f"evaluating smoothing {smoothing} {activation} {str(arch)}")
                result_dir = outer_dir.joinpath("inner", f"smoothing{smoothing}", activation,
                                                arch_to_str(arch))
                inner_uar_curves = []
                for inner_idx, (train_index, val_index) in tqdm(enumerate(inner_splits),
                                                                total=N_INNER_SPLITS):
                    results = load_or_train(
                        result_dir.joinpath(f"mlp_res_{inner_idx + 1}.pickle"),
                        X_outer_train[train_index], y_outer_train[train_index],
                        X_outer_train[val_index], y_outer_train[val_index],
                        arch, N_EPOCHS, smoothing, activation)
                    inner_uar_curves.append(np.asarray(results["uar"], dtype=float))

                # mean validation UAR per epoch; the number of epochs is selected too
                mean_uar_curve = np.nanmean(np.stack(inner_uar_curves), axis=0)
                best_epoch_idx = int(np.nanargmax(mean_uar_curve))
                print(f"mean inner uar: {mean_uar_curve[best_epoch_idx]} (epoch {best_epoch_idx + 1})")
                if mean_uar_curve[best_epoch_idx] > best["inner_uar"]:
                    best = {
                        "inner_uar": float(mean_uar_curve[best_epoch_idx]),
                        "epochs": best_epoch_idx + 1,
                        "arch": arch,
                        "smoothing": smoothing,
                        "activation": activation,
                    }

            # retrain the selected configuration on the whole outer training part
            # and evaluate it on the held-out outer test part
            print(f"{sex}, outer fold {outer_idx + 1}: best {best['arch']} {best['activation']} "
                  f"smoothing {best['smoothing']} epochs {best['epochs']} "
                  f"(inner uar {best['inner_uar']:.4f})")
            outer_results = load_or_train(
                outer_dir.joinpath(f"outer_res_smoothing{best['smoothing']}_{best['activation']}_"
                                   f"{arch_to_str(best['arch'])}_epochs{best['epochs']}.pickle"),
                X_outer_train, y_outer_train, X_outer_test, y_outer_test,
                best["arch"], best["epochs"], best["smoothing"], best["activation"])
            tp, tn = outer_results["tp"][-1], outer_results["tn"][-1]
            fp, fn = outer_results["fp"][-1], outer_results["fn"][-1]
            best["outer_uar"] = float(outer_results["uar"][-1])
            best["outer_acc"] = float((tp + tn) / (tp + tn + fp + fn))
            best["outer_results"] = outer_results
            with open(outer_dir.joinpath("best.pickle"), "wb") as output_file:
                pickle.dump(best, output_file)
            print(f"{sex}, outer fold {outer_idx + 1}: outer test uar {best['outer_uar']:.4f}, "
                  f"acc {best['outer_acc']:.4f}")
            outer_summary.append(best)

        outer_uars = [fold["outer_uar"] for fold in outer_summary]
        outer_accs = [fold["outer_acc"] for fold in outer_summary]
        with open(results_path.joinpath("nested_cv_summary.pickle"), "wb") as output_file:
            pickle.dump(outer_summary, output_file)
        print(f"{sex}: nested CV uar {np.mean(outer_uars):.4f} +- {np.std(outer_uars):.4f}, "
              f"acc {np.mean(outer_accs):.4f} +- {np.std(outer_accs):.4f}")

if __name__ == "__main__":
    main()
