"""
MLP architecture + hyper-parameter grid search trained with LBFGS.

The script is meant as a comparable baseline to ``kan_params_search.py``:
    * identical datasets, 10-fold stratified CV (shuffle, seed 42),
      MinMax scaling to (-1, 1) and CustomSMOTE resampling of the training folds
      (shared implementation in ``src/prepared_folds.py``, computed once per fold),
    * identical candidate architectures (hidden layer sizes derived from the
      number of input features in exactly the same way as for KAN),
    * LBFGS with the settings used inside ``KAN.fit`` (lr=1, max_iter=20,
      history_size=10, strong Wolfe line search, tolerances 1e-32), 5 full-batch steps,
    * identical objective structure ``loss + lambda * reg`` (KAN: lamb * reg_metric,
      MLP: lambda * sum of squared weights), label-smoothed loss, float64 precision,
    * identical per-step metrics stored in the same pickle format
      (train_loss, test_loss, reg, train_acc, train_uar, test_acc, test_tn,
      test_tp, test_fn, test_fp, test_uar) plus a ``config`` metadata entry.

Searched grid (6 x 3 x 3 x 3 x 2 = 324 settings, the same count as the KAN grid):
    * activation: GELU, Swish (SiLU), ReLU, Tanh, LeakyReLU(0.01), LeakyReLU(0.05)
    * label smoothing: 0.0, 0.1, 0.2
    * L2 regularization lambda: 1e-4, 1e-3, 1e-2 (penalty on weights, not biases)
    * dropout rate (after every hidden activation): 0.0, 0.1, 0.2
    * output layer: softmax (2 logits + cross-entropy) or
                    sigmoid (1 logit + binary cross-entropy)

Notes:
    * Optimizer: ``torch.optim.LBFGS``. PyKAN's LBFGS copy is the same algorithm but
      calls ``torch.manual_seed(0)`` at the start of every ``step()``, which reset the
      dropout masks to identical values in every step. The only other difference is
      the curvature-pair acceptance threshold (PyTorch: ys > 1e-10 hard-coded,
      PyKAN as used by KAN.fit: ys > 1e-32).
    * Dropout + LBFGS: LBFGS evaluates the closure many times per step (line search)
      and assumes a deterministic objective. Therefore one dropout mask per layer is
      sampled per LBFGS step and kept fixed for all closure evaluations within that
      step; masks are drawn from a model-owned generator seeded with the experiment
      seed (independent of the global RNG). Every step thus optimizes a different
      objective, so for dropout > 0 the LBFGS state (curvature history) is reset at
      the beginning of every step - pairs from the previous mask would mix gradients
      of two different objectives. For dropout = 0 the objective is fixed and the
      history is kept across steps, as in KAN.fit.
    * Logged ``train_loss`` and ``reg`` are recomputed after each LBFGS step at the
      accepted parameters (the last closure call can be a rejected line-search trial).
      ``train_loss`` is the optimization-mode data loss, i.e. with that step's dropout
      mask; ``test_loss`` and all accuracy/UAR metrics are in evaluation mode.
    * Label smoothing for the sigmoid output uses target = y * (1 - s) + s / 2, which
      is the same target distribution as CrossEntropyLoss(label_smoothing=s) for 2 classes.
    * Output heads: both heads model the same binary probability family, but they are
      not equivalent under L2. For the 2-logit softmax head only the difference of the
      two output rows matters; the penalty is minimized by splitting it evenly
      (w1 = -w2 = v/2), giving ||v||^2 / 2. The effective L2 on the output layer is
      therefore lambda/2 for softmax vs. lambda for sigmoid (hidden layers identical).
      Output type is thus confounded with output-layer regularization strength.
    * Directory names use the *actual* architecture ([.., 2] softmax, [.., 1] sigmoid).
      The nominal KAN-style width, the actual width and the output type are stored
      in ``results["config"]``.

Results are stored in
    results_mlp_lbfgs/<act>_smoothing<s>_l2<l>_dropout<d>_<output>/<sex>/<arch>/mlp_res_<fold>.pickle

Usage (datasets are independent, so they can run on different machines and the
result trees can simply be merged afterwards):
    python mlp_lbfgs_pipeline.py                  # all datasets
    python mlp_lbfgs_pipeline.py --sex women      # machine A
    python mlp_lbfgs_pipeline.py --sex men        # machine B
"""
import argparse
import os
import pickle
import random
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.prepared_folds import get_prepared_folds

RANDOM_SEED = 42
N_SPLITS = 10
STEPS = 5             # number of LBFGS steps (same as KAN)
LBFGS_MAX_ITER = 20   # iterations per LBFGS step (PyKAN default)
RESULTS_ROOT = Path(".", "results_mlp_lbfgs")
DATASETS = Path("", "training_data")

ACTIVATIONS = {
    "gelu": lambda: nn.GELU(),
    "swish": lambda: nn.SiLU(),
    "relu": lambda: nn.ReLU(),
    "tanh": lambda: nn.Tanh(),
    "leakyrelu0.01": lambda: nn.LeakyReLU(negative_slope=0.01),
    "leakyrelu0.05": lambda: nn.LeakyReLU(negative_slope=0.05),
}
EVALUATED_SMOOTHING = [0.0, 0.1, 0.2]
EVALUATED_L2 = [1e-4, 1e-3, 1e-2]
EVALUATED_DROPOUT = [0.0, 0.1, 0.2]
EVALUATED_OUTPUTS = ["softmax", "sigmoid"]

# Same environment as in kan_params_search.py
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
torch.set_default_dtype(torch.float64)
TORCH_DTYPE = torch.get_default_dtype()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(DEVICE)


def set_seed(seed):
    """
    Function to set seed for reproducibility.
    :param seed: (int) seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class FixedMaskDropout(nn.Module):
    """
    Inverted dropout whose mask stays fixed until ``resample()`` is called,
    so that the objective is deterministic within one LBFGS step.
    Masks are drawn from the given generator only.
    """
    def __init__(self, p, generator):
        super().__init__()
        self.p = p
        self.generator = generator
        self.mask = None

    def resample(self):
        """Discard the current mask, a new one is drawn at the next training forward pass."""
        self.mask = None

    def forward(self, x):
        """Apply the (fixed) dropout mask in training mode, identity otherwise."""
        if not self.training or self.p == 0.0:
            return x
        if self.mask is None:
            keep = torch.rand(x.shape, generator=self.generator, device=x.device,
                              dtype=x.dtype) >= self.p
            self.mask = keep.to(x.dtype) / (1.0 - self.p)
        elif self.mask.shape != x.shape:
            raise RuntimeError("Training-mode forward with a different input shape than the "
                               "one the dropout mask was sampled for.")
        return x * self.mask


class MLP(nn.Module):
    """
    Fully connected network. ``width`` follows the KAN convention, i.e.
    [n_inputs, hidden_1, ..., hidden_n, 2]. For the sigmoid output the last
    layer has a single unit (see ``self.width`` for the actual architecture).
    """
    def __init__(self, width, activation_factory, dropout, output, mask_seed=RANDOM_SEED):
        super().__init__()
        self.output = output
        self.dropout = dropout
        self.width = list(width[:-1]) + [2 if output == "softmax" else 1]
        self.mask_generator = torch.Generator(device=DEVICE)
        self.mask_generator.manual_seed(mask_seed)
        layers = []
        for i in range(len(self.width) - 1):
            layers.append(nn.Linear(self.width[i], self.width[i + 1]))
            if i < len(self.width) - 2:  # no activation/dropout after the output layer (logits)
                layers.append(activation_factory())
                if dropout > 0.0:
                    layers.append(FixedMaskDropout(dropout, self.mask_generator))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        """Forward pass, returns logits ((N, 2) for softmax, (N,) for sigmoid)."""
        out = self.network(x)
        return out if self.output == "softmax" else out.squeeze(-1)

    def predict(self, x):
        """Predicted class labels (0/1)."""
        logits = self(x)
        if self.output == "softmax":
            return torch.argmax(logits, dim=1)
        return (logits > 0).long()

    def resample_dropout(self):
        """Draw new dropout masks (called once per LBFGS step)."""
        for module in self.modules():
            if isinstance(module, FixedMaskDropout):
                module.resample()

    def l2_penalty(self):
        """Sum of squared weights of all linear layers (biases excluded)."""
        return sum((m.weight ** 2).sum() for m in self.modules() if isinstance(m, nn.Linear))


def make_loss_fn(output, smoothing):
    """
    Label-smoothed loss for the given output layer.
    :param output: (str) "softmax" or "sigmoid"
    :param smoothing: (float) label smoothing
    :return: callable(logits, labels) -> loss
    """
    if output == "softmax":
        return nn.CrossEntropyLoss(label_smoothing=smoothing)
    bce = nn.BCEWithLogitsLoss()

    def loss_fn(logits, labels):
        targets = labels.to(logits.dtype) * (1.0 - smoothing) + 0.5 * smoothing
        return bce(logits, targets)
    return loss_fn


def make_optimizer(model):
    """LBFGS with the settings used by PyKAN's KAN.fit."""
    return torch.optim.LBFGS(model.parameters(), lr=1., max_iter=LBFGS_MAX_ITER,
                             history_size=10, line_search_fn="strong_wolfe",
                             tolerance_grad=1e-32, tolerance_change=1e-32)


def get_archs(input_size):
    """
    Candidate architectures - exactly the same procedure as in kan_params_search.py.
    :param input_size: (int) number of input features
    :return: (list of lists) architectures in [in, h1, (h2), 2] format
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


def confusion(model, inputs, labels):
    """
    :return: (tuple of torch scalars) tn, tp, fn, fp
    """
    with torch.no_grad():
        predictions = model.predict(inputs)
    tn = ((predictions == 0) & (labels == 0)).sum().to(TORCH_DTYPE)
    tp = ((predictions == 1) & (labels == 1)).sum().to(TORCH_DTYPE)
    fn = ((predictions == 0) & (labels == 1)).sum().to(TORCH_DTYPE)
    fp = ((predictions == 1) & (labels == 0)).sum().to(TORCH_DTYPE)
    return tn, tp, fn, fp


def uar(tn, tp, fn, fp):
    """Unweighted average recall."""
    return 0.5 * (tp / (tp + fn) + tn / (tn + fp))


def fit(model, dataset, smoothing, l2_lambda):
    """
    Train the model with 5 full-batch LBFGS steps (as PyKAN ``KAN.fit(opt="LBFGS",
    batch=-1)``) and log the same metrics after every step.
    :param model: (MLP) model to train
    :param dataset: (dict) PyKAN-like dataset dictionary
    :param smoothing: (float) label smoothing
    :param l2_lambda: (float) L2 regularization strength (objective = loss + l2_lambda * sum(w^2))
    :return: (dict) results in the same format as KAN.fit
    """
    loss_fn = make_loss_fn(model.output, smoothing)
    optimizer = make_optimizer(model)
    x_train, y_train = dataset["train_input"], dataset["train_label"]
    x_test, y_test = dataset["test_input"], dataset["test_label"]

    results = {key: [] for key in ("train_loss", "test_loss", "reg",
                                   "train_acc", "train_uar", "test_acc", "test_tn",
                                   "test_tp", "test_fn", "test_fp", "test_uar")}

    def closure():
        optimizer.zero_grad()
        objective = loss_fn(model(x_train), y_train) + l2_lambda * model.l2_penalty()
        objective.backward()
        return objective

    for _ in range(STEPS):
        model.train()
        if model.dropout > 0.0:
            # new objective (new masks) -> discard curvature history of the previous one
            model.resample_dropout()
            optimizer = make_optimizer(model)
        optimizer.step(closure)

        with torch.no_grad():
            # recompute at the accepted parameters, same masks as used in this step
            train_loss = loss_fn(model(x_train), y_train)
            reg = model.l2_penalty()
            model.eval()
            test_loss = loss_fn(model(x_test), y_test)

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
        # PyKAN stores sqrt of the loss and the unscaled reg - keep the same convention
        results["train_loss"].append(torch.sqrt(train_loss).cpu().numpy())
        results["test_loss"].append(torch.sqrt(test_loss).cpu().numpy())
        results["reg"].append(reg.cpu().numpy())
    return results


def arch_to_dirname(arch):
    """[13, 26, 2] -> '13_26_2'."""
    return "_".join(str(a) for a in arch)


def to_torch_dataset(fold):
    """Prepared numpy fold -> PyKAN-like dataset dictionary on DEVICE."""
    return {
        "train_input": torch.from_numpy(fold["X_train"]).type(TORCH_DTYPE).to(DEVICE),
        "train_label": torch.from_numpy(fold["y_train"]).long().to(DEVICE),
        "test_input": torch.from_numpy(fold["X_test"]).type(TORCH_DTYPE).to(DEVICE),
        "test_label": torch.from_numpy(fold["y_test"]).long().to(DEVICE),
    }


def available_sexes():
    """Dataset names (sub-directories of training_data), e.g. ['men', 'women']."""
    return sorted(d.name for d in DATASETS.iterdir() if d.joinpath("datasets.npz").is_file())


def load_datasets(sexes=None):
    """
    Load the selected datasets and prepare their folds once.
    :param sexes: (str, list of str or None) dataset(s) to load, e.g. "women" or
                  ["men", "women"]; None loads all available datasets
    :return: (dict) sex -> (input_size, list of per-fold torch dataset dicts)
    """
    available = available_sexes()
    if sexes is None:
        sexes = available
    elif isinstance(sexes, str):
        sexes = [sexes]
    unknown = sorted(set(sexes) - set(available))
    if unknown:
        raise ValueError(f"Unknown dataset(s) {unknown}, available: {available}")

    prepared = {}
    for sex in sexes:
        data = np.load(DATASETS.joinpath(sex, "datasets.npz"))
        X, y = data['X'], data['y']
        folds = get_prepared_folds(X, y, n_splits=N_SPLITS, random_state=RANDOM_SEED)
        prepared[sex] = (X.shape[1], [to_torch_dataset(fold) for fold in folds])
    return prepared


def main(sexes=None):
    """
    Grid search over activation x smoothing x L2 x dropout x output x architectures.
    :param sexes: (str, list of str or None) dataset(s) to evaluate, None = all
    """
    print(f"The {DEVICE} will be used for the computation..")
    prepared = load_datasets(sexes)
    print(f"Evaluated datasets: {list(prepared)}")
    settings_set = product(ACTIVATIONS.items(), EVALUATED_SMOOTHING, EVALUATED_L2,
                           EVALUATED_DROPOUT, EVALUATED_OUTPUTS)
    for (act_name, act_factory), smoothing, l2_lambda, dropout, output in settings_set:
        setting_name = f"{act_name}_smoothing{smoothing}_l2{l2_lambda}_dropout{dropout}_{output}"
        for sex, (input_size, datasets) in prepared.items():
            results_path = RESULTS_ROOT.joinpath(setting_name, sex)

            for nominal_arch in get_archs(input_size):
                arch = nominal_arch[:-1] + [2 if output == "softmax" else 1]
                result_dir = results_path.joinpath(arch_to_dirname(arch))
                if result_dir.exists() and len(list(result_dir.iterdir())) == N_SPLITS:
                    continue
                result_dir.mkdir(parents=True, exist_ok=True)

                print(f"evaluating {setting_name}, {sex}, {arch}")
                for idx, dataset in enumerate(datasets):
                    # same seed for every fold (KAN(seed=RANDOM_SEED) does the same)
                    set_seed(RANDOM_SEED)
                    model = MLP(nominal_arch, act_factory, dropout, output).to(DEVICE)
                    results = fit(model, dataset, smoothing, l2_lambda)
                    results["config"] = {
                        "sex": sex, "fold": idx + 1,
                        "activation": act_name, "label_smoothing": smoothing,
                        "l2_lambda": l2_lambda, "dropout": dropout,
                        "output": output, "output_dim": model.width[-1],
                        "arch": model.width, "nominal_arch": nominal_arch,
                    }
                    print(f"fold {idx + 1}: max test uar {np.max(results['test_uar']):.4f}")

                    with open(result_dir.joinpath(f'mlp_res_{idx + 1}.pickle'), "wb") as output_file:
                        pickle.dump(results, output_file)


def parse_args():
    """Command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--sex", nargs="+", choices=available_sexes(), default=None,
                        help="dataset(s) to evaluate (default: all), e.g. --sex women")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args().sex)
