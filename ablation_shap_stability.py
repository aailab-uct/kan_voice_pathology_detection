"""Resumable manuscript ablations and held-out SHAP stability for updated KAN/MLP models.

Use --mode plan first. Defaults: 10x10 stratified CV, seeds 42..51, frozen settings and
training steps from the revised model manifest, and CUDA initialization matching the
paper's archives. CPU is an explicit diagnostic alternative. --mode summarize does
not require GPU access; source/runtime changes are recorded as provenance warnings.
KAN one-factor-at-a-time ablations vary
first hidden width, grid, spline degree, entropy coefficient, smoothing and regularizer.
Age removal retrains KAN/MLP with the remaining acoustic inputs BEFORE scaling/SMOTE.
The baseline is retrained too; existing prediction-only archives cannot provide SHAP
checkpoints. Hyperparameter variants keep other hidden widths, LR and step fixed.

Summaries use src.repeated_cv.py; paired UAR changes use bootstrap_significance.py
(recordings paired across repeats, with Holm correction across requested ablations).
Age strata describe the held-out predictions of full/no-age models; they are not an
age-matched training experiment. These analyses inherit the original selection bias;
there is no new nested tuning, external validation or speaker-disjoint inference.

SHAP GradientExplainer explains the pathology logit margin (logit_1 - logit_0) by
 default, or pathology probability. Backgrounds are random ORIGINAL training-fold
recordings, not SMOTE samples. Held-out recordings only are explained. Each checkpoint
is explained with three independent Monte Carlo seeds against the same background.
Per-feature ranks, top-k frequency, pairwise Spearman correlations/top-k Jaccard overlap,
and within-checkpoint explanation variability are exported. Fold statistics are
 descriptive: overlapping folds are not independent replicates. The output/feature
ordering and local-accuracy residuals are stored explicitly.

Run from the project root (or use absolute paths). No manuscript is modified.
  python ablation_shap_stability.py --mode plan
  python ablation_shap_stability.py --mode verify --n-repeats 1 --no-shap --no-plots
  python ablation_shap_stability.py --mode all
  python ablation_shap_stability.py --mode ablation --factors age
  python ablation_shap_stability.py --mode shap --shap-models kan
  python ablation_shap_stability.py --mode summarize

SHAP API: https://shap.readthedocs.io/en/latest/generated/shap.GradientExplainer.html
"""
import argparse
import contextlib
import copy
import csv
import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import pickle
import random
import time
import warnings

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler

from bootstrap_significance import (bootstrap_draws, compare_models, fingerprint, holm_adjust,
                                    indicators, mean_metrics)
from src.customsmote import CustomSMOTE
from src.repeated_cv import METRICS, evaluate, metrics_from_counts

ROOT = Path(__file__).resolve().parent
FACTORS = ('age', 'first_width', 'grid', 'k', 'entropy', 'smoothing', 'reg')
GRID = dict(first_width=list(range(4, 41, 4)), grid=[5, 6, 7, 8], k=[3, 4, 5],
            entropy=[.01, .1, 1.], smoothing=[0., .1, .2],
            reg=['edge_forward_spline_n', 'edge_forward_sum', 'edge_forward_spline_u'])
CONFIG_KEYS = ('arch', 'lr', 'smoothing', 'activation', 'grid', 'k', 'entropy', 'reg')
# Bump this for intentional optimizer/preprocessing changes, not reporting edits.
TRAINING_PROTOCOL_VERSION = 1
TRAINING_KEYS = ('config', 'steps', 'model', 'sex', 'repetition', 'fold', 'split_seed',
                 'n_splits', 'data_hash', 'features', 'columns', 'dtype')
PROVENANCE_DRIFTS = {}
CACHED_TRAINING_DEVICES = set()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def versions(shap=False):
    packages = ['numpy', 'torch', 'scikit-learn', 'imbalanced-learn', 'pykan']
    if shap:
        packages.append('shap')
    return {name: importlib.metadata.version(name) for name in packages}


def code_hash():
    return digest({str(p.relative_to(ROOT)): file_hash(p) for p in
                   [Path(__file__).resolve(), ROOT / 'mlp_adam_training.py',
                    ROOT / 'src/customsmote.py', ROOT / 'src/prepared_folds.py']})


def load_data(data_root, features_csv, sex):
    """Reconstruct CSV scalar order and verify every row against the prepared dataset."""
    with np.load(Path(data_root) / sex / 'datasets.npz') as data:
        X, y = data['X'], data['y']
    rows, labels, ids, names = [], [], [], None
    with Path(features_csv).open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            if int(row['sex']) != {'men': 0, 'women': 1}[sex]:
                continue
            values, row_names = [], []
            for key, value in row.items():
                if key in ('session_id', 'pathology', 'sex', 'nan'):
                    continue
                if value.lstrip().startswith('['):
                    vector = json.loads(value)
                    values.extend(float(v) for v in vector)
                    row_names.extend(f'{key}_{i}' for i in range(len(vector)))
                else:
                    values.append(float(value))
                    row_names.append(key)
            if names is not None and names != row_names:
                raise ValueError('Inconsistent vector lengths/feature order in features.csv')
            names = row_names
            rows.append(values)
            labels.append(int(row['pathology']))
            ids.append(row['session_id'])
    expected = np.asarray(rows, dtype=np.float32)
    if (X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or not np.isfinite(X).all()
            or set(np.unique(y)) != {0, 1} or not np.array_equal(X, expected)
            or not np.array_equal(y, labels) or not names or names.count('age') != 1):
        raise ValueError(f'{sex}: datasets.npz and feature CSV/order/labels disagree')
    return X, y, names, np.asarray(ids, dtype=str)


def specs_from_manifest(path, sex, models, step_override=None):
    manifest = json.loads(Path(path).read_text())
    manifest = manifest.get('models', manifest)
    specs = {}
    for name in models:
        item = manifest[sex][name]
        steps = step_override if step_override is not None else int(item['step'])
        if steps < 1:
            raise ValueError('A fixed positive common training step is required')
        config = {k: copy.deepcopy(v) for k, v in item['config'].items() if k in CONFIG_KEYS}
        if config['arch'][0] != 20 or len(config['arch']) < 2:
            raise ValueError('Manifest must describe the revised 20-input models')
        specs[name] = dict(config=config, steps=steps, reference_source=item.get('source'))
    return specs


def make_variants(model, spec, names, factors, grid):
    """OAT variants; change only the requested factor and input width for age removal."""
    full = dict(name='full', factor='baseline', value='full', columns=list(range(len(names))),
                **copy.deepcopy(spec))
    output = [full]
    if 'age' in factors:
        reduced = copy.deepcopy(full)
        reduced.update(name='no_age', factor='age', value='excluded',
                       columns=[i for i, name in enumerate(names) if name != 'age'])
        reduced['config']['arch'][0] = len(reduced['columns'])
        output.append(reduced)
    if model == 'kan':
        for factor in factors:
            if factor == 'age':
                continue
            for value in grid[factor]:
                current = full['config']['arch'][1] if factor == 'first_width' else full['config'][factor]
                if value == current:
                    continue
                variant = copy.deepcopy(full)
                variant.update(name=f'{factor}_{value}', factor=factor, value=value)
                if factor == 'first_width':
                    variant['config']['arch'][1] = int(value)
                else:
                    variant['config'][factor] = value
                output.append(variant)
    return output


def prepare_fold(X, y, train_index, test_index, columns, seed):
    """Exclude features first; fit scaling and SMOTE on training observations only."""
    scaler = MinMaxScaler(feature_range=(-1, 1))
    train = scaler.fit_transform(X[train_index][:, columns]).astype(np.float32)
    test = scaler.transform(X[test_index][:, columns]).astype(np.float32)
    resampled, labels = CustomSMOTE(random_state=seed).fit_resample(train, y[train_index])
    return dict(train=resampled, labels=labels, test=test, test_labels=y[test_index], background=train,
                train_index=train_index, test_index=test_index)


def seed_all(seed, torch):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(model_name, config, seed, device):
    import torch
    if model_name == 'mlp':
        # Importing the original module establishes dtype/device defaults; override explicitly.
        from mlp_adam_training import MLP
        torch.set_default_dtype(torch.float64)
        torch.set_default_device(device)
        seed_all(seed, torch)
        return MLP(list(config['arch']), config['activation']).to(device)
    from kan import KAN
    torch.set_default_dtype(torch.float64)
    torch.set_default_device(device)
    seed_all(seed, torch)
    return KAN(width=list(config['arch']), grid=config['grid'], k=config['k'], seed=seed,
               auto_save=False, save_act=True, device=device).to(device)


def train_model(model_name, model, fold, config, steps, device, log_path):
    """Train a fixed number of updates; no validation-driven stopping/selection."""
    import torch
    data = {key: torch.as_tensor(value, dtype=dtype, device=device)
            for key, value, dtype in [('train_input', fold['train'], torch.float64),
                                      ('train_label', fold['labels'], torch.long),
                                      ('test_input', fold['test'], torch.float64)]}
    if model_name == 'kan':
        # Preserve PyKAN's test-batch RNG consumption from the published pipeline.
        # Its test loss is logging-only; weights and fixed update count do not use it.
        fit_data = dict(data, test_label=torch.as_tensor(fold['test_labels'], dtype=torch.long, device=device))
        with log_path.open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            model.fit(fit_data, opt='Adam', steps=steps, lr=config['lr'], batch=-1,
                      update_grid=False, lamb=.001, lamb_entropy=config['entropy'],
                      reg_metric=config['reg'], metrics=(),
                      loss_fn=torch.nn.CrossEntropyLoss(label_smoothing=config['smoothing']))
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
        objective = torch.nn.CrossEntropyLoss(label_smoothing=config['smoothing'])
        for _ in range(steps):
            model.train()
            optimizer.zero_grad()
            loss = objective(model(data['train_input']), data['train_label'])
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        logits = model(data['test_input'])
        if not torch.isfinite(logits).all():
            raise ValueError('Non-finite held-out logits')
        predictions = logits.argmax(dim=1).cpu().numpy().astype(np.int8)
    return predictions


def atomic_npz(path, **arrays):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def training_core(identity, summary_only=False):
    """Normalize legacy schema-1 caches and separate training rules from provenance."""
    if identity.get('schema') not in (1, 2):
        raise ValueError(f"Unsupported cache schema: {identity.get('schema')}")
    core = {key: identity.get(key) for key in TRAINING_KEYS}
    core['training_protocol'] = identity.get('training_protocol', 1)
    if not summary_only:
        core['device'] = identity.get('device')
    return core


def provenance(identity):
    if identity.get('schema') == 2:
        return dict(identity.get('provenance', {}), device=identity.get('device'))
    return {key: identity.get(key) for key in
            ('threads', 'environment', 'code_hash', 'runtime', 'device')}


def note_provenance(cached, current, path):
    """Keep a drift ledger and warn once per distinct change, never rewrite artifacts."""
    changed = {key: dict(cached=cached.get(key), current=current.get(key))
               for key in sorted(set(cached) | set(current)) if cached.get(key) != current.get(key)}
    if not changed:
        return
    key = digest(changed)
    if key not in PROVENANCE_DRIFTS:
        PROVENANCE_DRIFTS[key] = dict(first_artifact=str(path), fields=changed, occurrences=0)
        warnings.warn(f"Reusing cached artifact with provenance differences ({', '.join(changed)}): "
                      f"{path}. Original provenance is retained in the report.", UserWarning)
    PROVENANCE_DRIFTS[key]['occurrences'] += 1


def validate_training_identity(cached, expected, path, summary_only=False):
    old, new = training_core(cached, summary_only), training_core(expected, summary_only)
    mismatches = [key for key in new if old[key] != new[key]]
    if mismatches:
        raise ValueError(f"Cache metadata/split mismatch ({', '.join(mismatches)}): {path}. "
                         'Select the original training protocol or use a separate output root.')
    CACHED_TRAINING_DEVICES.add(cached.get('device'))
    note_provenance(provenance(cached), provenance(expected), path)


def load_cached(path, expected, test_index, summary_only=False, return_identity=False):
    with np.load(path, allow_pickle=False) as data:
        cached_identity = json.loads(str(data['identity']))
        validate_training_identity(cached_identity, expected, path, summary_only)
        if not np.array_equal(data['test_index'], test_index):
            raise ValueError(f'Cache metadata/split mismatch: {path}. Use a separate output root.')
        pred = data['prediction'].copy()
    if pred.shape != test_index.shape or not np.isin(pred, [0, 1]).all():
        raise ValueError(f'Invalid predictions in {path}')
    return (pred, cached_identity) if return_identity else pred


def shap_selection(fold, identity, args):
    seed = args.seed + 100000 + 1000 * identity['repetition'] + identity['fold']
    rng = np.random.default_rng(seed)
    bg = np.sort(rng.choice(len(fold['train_index']), min(args.background_size, len(fold['train_index'])), replace=False))
    test = (np.arange(len(fold['test_index'])) if args.max_explain is None else
            np.sort(rng.choice(len(fold['test_index']), min(args.max_explain, len(fold['test_index'])), replace=False)))
    return seed, bg, test


def shap_identity(fold, training, state_path, args, run):
    seed, bg, test = shap_selection(fold, training, args)
    return dict(training=training, checkpoint_sha256=file_hash(state_path), output=args.shap_output,
                background_indices=fold['train_index'][bg].tolist(),
                test_indices=fold['test_index'][test].tolist(), samples=args.shap_samples,
                runtime=versions(shap=True), batch_size=args.shap_batch_size,
                seed=seed + 1000000 * (run + 1))


def read_shap(path, expected, names, summary_only=False):
    with np.load(path, allow_pickle=False) as data:
        cached = json.loads(str(data['identity']))
        validate_training_identity(cached['training'], expected['training'], path, summary_only)
        critical = ('checkpoint_sha256', 'output', 'background_indices', 'test_indices',
                    'samples', 'batch_size', 'seed')
        if (any(cached.get(key) != expected.get(key) for key in critical)
                or data['feature_names'].tolist() != names
                or not np.array_equal(data['test_index'], expected['test_indices'])
                or not np.array_equal(data['background_index'], expected['background_indices'])
                or data['values'].shape != (len(expected['test_indices']), len(names))
                or not np.isfinite(data['values']).all() or not np.isfinite(data['residual']).all()
                or set(data['test_index']) & set(data['background_index'])):
            raise ValueError(f'SHAP data/identity mismatch: {path}. Use a separate output root.')
        note_provenance(dict(shap_runtime=cached.get('runtime')),
                        dict(shap_runtime=expected.get('runtime')), path)
        return data['values'].copy(), data['residual'].copy(), len(data['test_index'])


def fold_identity(variant, model, sex, rep, idx, data_hash, names, args, runtime):
    return dict(schema=2, training_protocol=TRAINING_PROTOCOL_VERSION,
                config=variant['config'], steps=variant['steps'], model=model, sex=sex,
                repetition=rep, fold=idx, split_seed=args.seed + rep, n_splits=args.n_splits,
                data_hash=data_hash, features=[names[i] for i in variant['columns']],
                columns=variant['columns'], dtype='float64', device=args.device,
                provenance=dict(threads=args.threads, environment={key: os.environ.get(key) for key in
                    ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                     'CUBLAS_WORKSPACE_CONFIG', 'PYTHONHASHSEED']},
                code_hash=args.code_hash, runtime=runtime))


def explain_fold(model, fold, state_path, identity, names, args, prefix):
    """Repeat expected-gradients explanations of a fixed binary output, on held-out inputs."""
    import torch
    import shap
    class Output(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
        def forward(self, x):
            logits = self.base(x)
            return ((logits[:, 1] - logits[:, 0])[:, None] if args.shap_output == 'margin'
                    else torch.softmax(logits, dim=1)[:, 1:2])
    model.eval()
    if identity['model'] == 'kan':
        model.save_act = False
    wrapped = Output(model).eval()
    # Model identity fixes the data/order and seed. Independent explanation seeds do not retrain.
    _, bg_local, test_local = shap_selection(fold, identity, args)
    bg = torch.as_tensor(fold['background'][bg_local], dtype=torch.float64, device=args.device)
    test = torch.as_tensor(fold['test'][test_local], dtype=torch.float64, device=args.device)
    for run in range(args.explanation_repeats):
        path = prefix.with_name(prefix.name + f'_shap{run + 1}.npz')
        expected = shap_identity(fold, identity, state_path, args, run)
        if path.exists():
            read_shap(path, expected, names)
            continue
        seed_all(expected['seed'], torch)
        explainer = shap.GradientExplainer(wrapped, bg, batch_size=args.shap_batch_size)
        values = explainer.shap_values(test, nsamples=args.shap_samples, rseed=expected['seed'])
        if isinstance(values, list):
            if len(values) != 1:
                raise ValueError('Expected exactly one explained binary output')
            values = values[0]
        values = np.asarray(values)
        if values.shape == (len(test), len(names), 1):
            values = values[..., 0]
        if values.shape != (len(test), len(names)) or not np.isfinite(values).all():
            raise ValueError(f'Unexpected/non-finite SHAP values: {values.shape}')
        with torch.no_grad():
            baseline = float(wrapped(bg).mean().item())
            output = wrapped(test).cpu().numpy().ravel()
        atomic_npz(path, identity=json.dumps(expected, sort_keys=True), values=values,
                   feature_names=np.asarray(names), test_index=fold['test_index'][test_local],
                   background_index=fold['train_index'][bg_local], output=output, baseline=baseline,
                   residual=output - baseline - values.sum(axis=1))
        print(f"SHAP {identity['sex']} {identity['model']} {prefix.parent.name} "
              f"r{identity['repetition'] + 1} f{identity['fold'] + 1} seed {run + 1}", flush=True)


def fit_variant(X, y, names, sex, model_name, variant, args, runtime, prepared):
    """All folds of one case; weights and predictions are written atomically per fold."""
    import torch
    directory = args.output_root / 'folds' / sex / model_name / variant['name']
    directory.mkdir(parents=True, exist_ok=True)
    predictions = np.empty((args.n_repeats, len(y)), dtype=np.int8)
    runs = []
    for rep in range(args.n_repeats):
        cv = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed + rep)
        for idx, (train_index, test_index) in enumerate(cv.split(X, y)):
            prefix = directory / f'r{rep + 1}_f{idx + 1}'
            path, state_path = prefix.with_suffix('.npz'), prefix.with_suffix('.pt')
            expected = fold_identity(variant, model_name, sex, rep, idx, fingerprint(X, y), names, args, runtime)
            needs_shap = (not args.no_shap and args.mode in ('all', 'shap') and model_name in args.shap_models
                          and variant['name'] in args.shap_variants)
            exists = path.exists()
            training_identity = expected
            if exists:
                pred, training_identity = load_cached(path, expected, test_index,
                    summary_only=args.mode == 'summarize', return_identity=True)
                if needs_shap:
                    with np.load(path, allow_pickle=False) as cached:
                        if str(cached['checkpoint_sha256']) != file_hash(state_path):
                            raise ValueError(f'Checkpoint does not match cached predictions: {state_path}')
            elif args.mode == 'summarize':
                raise FileNotFoundError(f'Incomplete case: {path}')
            if args.mode == 'summarize':
                fold, model = None, None
            else:
                if not exists or needs_shap:
                    key = (rep, idx, tuple(variant['columns']))
                    if key not in prepared:
                        prepared[key] = prepare_fold(X, y, train_index, test_index, variant['columns'], args.seed + rep)
                    fold = prepared[key]
                model = None
                if not exists:
                    model = build_model(model_name, variant['config'], args.seed + rep, args.device)
                    start = time.perf_counter()
                    pred = train_model(model_name, model, fold, variant['config'], variant['steps'], args.device, prefix.with_suffix('.log'))
                    temporary = state_path.with_suffix('.tmp')
                    torch.save(model.state_dict(), temporary)
                    temporary.replace(state_path)
                    atomic_npz(path, identity=json.dumps(expected, sort_keys=True), prediction=pred,
                               test_index=test_index, train_index=train_index,
                               checkpoint_sha256=file_hash(state_path),
                               training_seconds=time.perf_counter() - start)
                    print(f"FIT {sex} {model_name} {variant['name']} r{rep + 1} f{idx + 1}", flush=True)
                if needs_shap:
                    if not state_path.exists():
                        raise FileNotFoundError(f'Missing trained checkpoint: {state_path}')
                    if model is None:
                        model = build_model(model_name, variant['config'], args.seed + rep, args.device)
                        model.load_state_dict(torch.load(state_path, map_location=args.device, weights_only=True))
                    explain_fold(model, fold, state_path, training_identity,
                                 [names[i] for i in variant['columns']], args, prefix)
            predictions[rep, test_index] = pred
            uar = .5 * (np.mean(pred[y[test_index] == 0] == 0) + np.mean(pred[y[test_index] == 1] == 1))
            runs.append(dict(rep=rep, fold=idx, test_index=test_index, test_pred=pred[None, :], test_uar=[uar]))
    return predictions, runs


def age_strata(predictions, X, y, names, args):
    ages = X[:, names.index('age')]
    if np.min(ages) < args.age_bins[0] or np.max(ages) >= args.age_bins[-1]:
        raise ValueError('Age bins must cover every recording (left inclusive, right exclusive)')
    rows = []
    for low, high in zip(args.age_bins[:-1], args.age_bins[1:]):
        mask = (ages >= low) & (ages < high)
        counts = [int(np.sum(y[mask] == c)) for c in [0, 1]]
        status = 'ok' if min(counts) >= args.min_stratum_class else 'insufficient_class_count'
        if min(counts) == 0:
            rows.append(dict(age_low=low, age_high=high, n_healthy=counts[0], n_pathological=counts[1],
                             metric='all', status=status, estimate=np.nan, ci_low=np.nan, ci_high=np.nan))
            continue
        contribution = indicators(predictions[:, mask], y[mask])[None, ...]
        estimates = mean_metrics(contribution.sum(axis=1), METRICS)[0]
        boot = (bootstrap_draws(contribution, METRICS, args.n_boot, args.seed, 128)[:, 0]
                if status == 'ok' else None)
        for k, metric in enumerate(METRICS):
            finite = boot[:, k][np.isfinite(boot[:, k])] if boot is not None else np.array([])
            ci = np.quantile(finite, [.025, .975]) if len(finite) >= 2 else [np.nan, np.nan]
            rows.append(dict(age_low=low, age_high=high, n_healthy=counts[0], n_pathological=counts[1],
                             metric=metric, status=status, estimate=estimates[k], ci_low=ci[0], ci_high=ci[1],
                             bootstrap_valid=len(finite)))
    return rows


def archive_agreement(runs, variant, model, y):
    """Diagnostic only: never substitute archived baseline predictions in paired effects."""
    rows = []
    source = variant.get('reference_source')
    for run in runs:
        row = dict(repetition=run['rep'] + 1, fold=run['fold'] + 1, step=variant['steps'])
        path = (Path(source) / f"{model}_res_r{run['rep'] + 1}_f{run['fold'] + 1}.pickle"
                if source else None)
        row['source'] = str(path) if path else ''
        if path is None or not path.is_file():
            rows.append(dict(row, status='reference_unavailable'))
            continue
        with path.open('rb') as handle:
            original = pickle.load(handle)
        if not np.array_equal(run['test_index'], original.get('test_index')):
            rows.append(dict(row, status='different_split'))
            continue
        original_config = original.get('config', {})
        if any(original_config.get(k) != v for k, v in variant['config'].items()):
            rows.append(dict(row, status='different_configuration'))
            continue
        predictions = np.asarray(original.get('test_pred'))
        if (predictions.ndim != 2 or len(predictions) < variant['steps']
                or predictions.shape[1] != len(run['test_index'])):
            rows.append(dict(row, status='reference_step_unavailable'))
            continue
        reference = predictions[variant['steps'] - 1]
        if not np.isin(reference, [0, 1]).all():
            raise ValueError(f'Invalid archived predictions: {path}')
        predicted = run['test_pred'][0]
        labels = y[run['test_index']]
        differences = int(np.sum(reference != predicted))
        old_uar = .5 * (np.mean(reference[labels == 0] == 0) + np.mean(reference[labels == 1] == 1))
        rows.append(dict(row, status='match' if differences == 0 else 'prediction_difference',
                         n_recordings=len(reference), differing_predictions=differences,
                         agreement=float(np.mean(reference == predicted)), reference_uar=old_uar,
                         current_uar=float(run['test_uar'][0]), source_sha256=file_hash(path)))
    return rows


def stability_tables(importances, fold_ids, names, top_k):
    """Descriptive rank statistics; undefined constant-vector correlations remain NaN."""
    values = np.asarray(importances, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(names) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Expected nonnegative finite fold-by-feature importances')
    ranks = np.array([rankdata(-row, method='average') for row in values])
    sets = [set(np.argsort(-row, kind='stable')[:min(top_k, len(names))]) for row in values]
    feature = pd.DataFrame(dict(feature=names, mean_abs=values.mean(axis=0),
                                importance_std=values.std(axis=0), rank_mean=ranks.mean(axis=0),
                                rank_std=ranks.std(axis=0), rank_min=ranks.min(axis=0), rank_max=ranks.max(axis=0),
                                top_k_frequency=[np.mean([i in s for s in sets]) for i in range(len(names))]))
    totals = values.sum(axis=1, keepdims=True)
    fractions = np.divide(values, totals, out=np.zeros_like(values), where=totals > 0)
    feature['mean_fraction'], feature['fraction_std'] = fractions.mean(axis=0), fractions.std(axis=0)
    pairs = []
    for i, j in itertools.combinations(range(len(values)), 2):
        correlation = (float(spearmanr(values[i], values[j]).statistic)
                       if np.ptp(values[i]) > 0 and np.ptp(values[j]) > 0 else np.nan)
        pairs.append(dict(repetition_a=fold_ids[i][0], fold_a=fold_ids[i][1],
                          repetition_b=fold_ids[j][0], fold_b=fold_ids[j][1],
                          spearman=correlation, top_k_jaccard=len(sets[i] & sets[j]) / len(sets[i] | sets[j])))
    return feature, pd.DataFrame(pairs)


def summarize_shap(sex, model, variant, args):
    directory = args.output_root / 'folds' / sex / model / variant['name']
    means, fold_ids, sizes, residuals, mc_rows, names, fold_rows = [], [], [], [], [], None, []
    for rep in range(args.n_repeats):
        for fold in range(args.n_splits):
            explanations = []
            prefix = directory / f'r{rep + 1}_f{fold + 1}'
            with np.load(prefix.with_suffix('.npz'), allow_pickle=False) as training:
                identity = json.loads(str(training['identity']))
                selection = dict(train_index=training['train_index'], test_index=training['test_index'])
                if str(training['checkpoint_sha256']) != file_hash(prefix.with_suffix('.pt')):
                    raise ValueError(f'Checkpoint/prediction mismatch: {prefix}')
            for run in range(args.explanation_repeats):
                path = directory / f'r{rep + 1}_f{fold + 1}_shap{run + 1}.npz'
                current_names = identity['features']
                if names is not None and names != current_names:
                    raise ValueError('SHAP feature order changed between folds')
                names = current_names
                expected = shap_identity(selection, identity, prefix.with_suffix('.pt'), args, run)
                values, residual, size = read_shap(path, expected, names, summary_only=args.mode == 'summarize')
                explanations.append(np.abs(values).mean(axis=0))
                residuals.extend(np.abs(residual).tolist())
            _, within = stability_tables(explanations, [(rep + 1, fold + 1)] * len(explanations), names, args.top_k)
            if not within.empty:
                seeds = list(itertools.combinations(range(1, args.explanation_repeats + 1), 2))
                within['explanation_a'], within['explanation_b'] = zip(*seeds)
                within['sex'], within['model'], within['variant'] = sex, model, variant['name']
                mc_rows.extend(within.to_dict('records'))
            means.append(np.mean(explanations, axis=0))
            fold_ids.append((rep + 1, fold + 1))
            sizes.append(size)
            for name, value in zip(names, means[-1]):
                fold_rows.append(dict(sex=sex, model=model, variant=variant['name'], repetition=rep + 1,
                                      fold=fold + 1, feature=name, mean_abs=value, n_explained=size))
    feature, pairs = stability_tables(means, fold_ids, names, args.top_k)
    feature['pooled_mean_abs'] = np.average(means, axis=0, weights=sizes)
    for table in [feature, pairs]:
        table.insert(0, 'variant', variant['name'])
        table.insert(0, 'model', model)
        table.insert(0, 'sex', sex)
    return feature, pairs, mc_rows, fold_rows, dict(sex=sex, model=model, variant=variant['name'],
        n_folds=len(means), output=args.shap_output, explanation_repeats=args.explanation_repeats,
        mean_spearman=float(pairs.spearman.mean()) if not pairs.empty else np.nan,
        median_spearman=float(pairs.spearman.median()) if not pairs.empty else np.nan,
        mean_top_k_jaccard=float(pairs.top_k_jaccard.mean()) if not pairs.empty else np.nan,
        mean_absolute_local_accuracy_residual=float(np.mean(residuals)),
        top_k=min(args.top_k, len(names)), n_explanation_records=int(sum(sizes)))


def write_plots(report):
    """Scientific PNG figures from the exported numerical tables (no extra fitting)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder = report / 'figures'
    folder.mkdir(exist_ok=True)
    performance = pd.read_csv(report / 'performance.csv')
    for (sex, model), rows in performance[performance.metric == 'uar'].groupby(['sex', 'model']):
        full = rows[rows.variant == 'full']
        for factor, subset in rows[rows.variant != 'full'].groupby('factor'):
            data = pd.concat([full, subset])
            fig, ax = plt.subplots(figsize=(max(5, len(data) * .75), 4))
            x = np.arange(len(data))
            ax.vlines(x, data.ci_low, data.ci_high, color='tab:blue')
            ax.scatter(x, data.estimate, color='tab:blue')
            ax.set(xticks=x, xticklabels=data.variant.str.replace('edge_forward_', '', regex=False),
                   ylabel='Pooled UAR (marginal 95% bootstrap interval)',
                   title=f'{sex.title()} / {model.upper()} / {factor} (fixed step)')
            ax.tick_params(axis='x', labelrotation=55)
            fig.tight_layout()
            fig.savefig(folder / f'{sex}_{model}_{factor}.png', dpi=300)
            plt.close(fig)
    source = report / 'shap_feature_stability.csv'
    if source.exists():
        for (sex, model, variant), data in pd.read_csv(source).groupby(['sex', 'model', 'variant']):
            data = data.sort_values('mean_fraction')
            fig, ax = plt.subplots(figsize=(7, max(4, .25 * len(data))))
            ax.barh(data.feature, data.mean_fraction, xerr=data.fraction_std, color='tab:blue')
            ax.set(xlabel='Mean attribution fraction (error bars: fold SD)',
                   title=f'{sex.title()} / {model.upper()} / {variant}')
            fig.tight_layout()
            fig.savefig(folder / f'{sex}_{model}_{variant}_shap_importance.png', dpi=300)
            plt.close(fig)
        pairs = pd.read_csv(report / 'shap_fold_pairs.csv')
        for (sex, model, variant), data in pairs.groupby(['sex', 'model', 'variant']):
            ids = sorted(set(zip(data.repetition_a, data.fold_a)) | set(zip(data.repetition_b, data.fold_b)))
            positions = {key: i for i, key in enumerate(ids)}
            matrix = np.eye(len(ids))
            for row in data.itertuples():
                i, j = positions[(row.repetition_a, row.fold_a)], positions[(row.repetition_b, row.fold_b)]
                matrix[i, j] = matrix[j, i] = row.spearman
            fig, ax = plt.subplots(figsize=(6, 5))
            im = ax.imshow(matrix, vmin=-1, vmax=1, cmap='coolwarm')
            ax.set(title=f'{sex.title()} / {model.upper()} / {variant}: rank agreement',
                   xlabel='CV checkpoint', ylabel='CV checkpoint')
            fig.colorbar(im, ax=ax, label='Spearman correlation')
            fig.tight_layout()
            fig.savefig(folder / f'{sex}_{model}_{variant}_shap_rank_agreement.png', dpi=300)
            plt.close(fig)


def main(args):
    if args.n_splits < 2 or args.n_boot < 2:
        raise ValueError('n_splits and n_boot must be at least two')
    PROVENANCE_DRIFTS.clear()
    CACHED_TRAINING_DEVICES.clear()
    if args.no_shap and args.mode == 'shap':
        raise ValueError('--no-shap is incompatible with --mode shap')
    for selected in [args.sex, args.models, args.factors, args.shap_models, args.shap_variants]:
        if len(set(selected)) != len(selected):
            raise ValueError('Selectors must not contain duplicates')
    if set(args.shap_models) - set(args.models):
        if args.mode in ('all', 'shap') and not args.no_shap:
            raise ValueError('--shap-models must be included in --models')
    if (len(args.age_bins) < 2 or not np.isfinite(args.age_bins).all()
            or any(a >= b for a, b in zip(args.age_bins[:-1], args.age_bins[1:]))):
        raise ValueError('Age bins must be strictly increasing')
    args.code_hash = code_hash()
    grid = copy.deepcopy(GRID)
    if args.grid_json:
        override = json.loads(args.grid_json.read_text())
        if set(override) - set(GRID) or any(not isinstance(v, list) or not v for v in override.values()):
            raise ValueError('Grid overrides must be nonempty lists of known KAN factors')
        grid.update(override)
    for key in ('grid', 'k', 'first_width'):
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in grid[key]):
            raise ValueError(f'{key} values must be positive integers')
    if (any(not isinstance(v, (int, float)) or not np.isfinite(v) or v < 0 for v in grid['entropy'])
            or any(not isinstance(v, (int, float)) or not 0 <= v < 1 for v in grid['smoothing'])
            or set(grid['reg']) - set(GRID['reg'])):
        raise ValueError('Invalid entropy, smoothing or regularization values')
    cases, datasets = {}, {}
    for sex in args.sex:
        X, y, names, ids = load_data(args.data_root, args.features_csv, sex)
        if min(np.sum(y == 0), np.sum(y == 1)) < args.n_splits:
            raise ValueError('Not enough observations per class for the requested CV')
        datasets[sex] = X, y, names, ids
        specs = specs_from_manifest(args.manifest, sex, args.models, args.steps)
        if 'age' not in args.factors and 'no_age' in args.shap_variants and args.mode == 'shap':
            raise ValueError('SHAP no_age requires --factors age (or request --shap-variants full)')
        cases[sex] = {model: make_variants(model, spec, names, args.factors, grid) for model, spec in specs.items()}
        if args.mode == 'shap':
            cases[sex] = {model: [v for v in variants if v['name'] in args.shap_variants]
                          for model, variants in cases[sex].items() if model in args.shap_models}
        elif args.mode == 'verify':
            cases[sex] = {model: variants[:1] for model, variants in cases[sex].items()}
    args.output_root.mkdir(parents=True, exist_ok=True)
    arguments = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    plan = dict(arguments=arguments, cases=cases, protocol=__doc__,
                sources=dict(manifest=file_hash(args.manifest), features=file_hash(args.features_csv)),
                datasets={sex: dict(fingerprint=fingerprint(d[0], d[1]), n=len(d[1]), features=d[2])
                          for sex, d in datasets.items()})
    suffix = 'plan' if args.mode == 'plan' else f'run_{args.mode}'
    (args.output_root / f'{suffix}.json').write_text(json.dumps(plan, indent=2, allow_nan=False) + '\n')
    for sex, models in cases.items():
        print(sex, {name: len(variants) for name, variants in models.items()},
              f'{args.n_repeats}x{args.n_splits} folds; frozen training steps', flush=True)
    if args.mode == 'plan':
        return plan
    if args.mode != 'summarize':
        import torch
        args.device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
        if args.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for manuscript model reproduction but unavailable here. '
                               'Use --device cpu only for diagnostic retraining, or --mode summarize for saved results.')
        if args.device == 'cpu':
            warnings.warn('CPU retraining is diagnostic: the archived manuscript models used CUDA initialization. '
                          'Check baseline_archive_agreement.csv before interpreting reproduction.', UserWarning)
        torch.set_num_threads(args.threads)
    runtime = versions()
    (args.output_root / f'execution_{args.mode}.json').write_text(json.dumps(
        dict(device=None if args.mode == 'summarize' else args.device,
             requested_device=args.device, threads=args.threads, runtime=runtime, code_hash=args.code_hash), indent=2))
    summary_rows, effects, strata, baseline_audit = [], [], [], []
    shap_features, shap_pairs, shap_mc, shap_folds, shap_summary = [], [], [], [], []
    for sex, models in cases.items():
        X, y, names, ids = datasets[sex]
        prepared = {}
        for model_name, variants in models.items():
            baseline = None
            for variant in variants:
                predictions, runs = fit_variant(X, y, names, sex, model_name, variant, args, runtime, prepared)
                evaluation = evaluate(runs, y, rule='last', n_boot=args.n_boot, seed=args.seed)
                for metric, row in evaluation['table'].iterrows():
                    summary_rows.append(dict(sex=sex, model=model_name, variant=variant['name'],
                        factor=variant['factor'], value=variant['value'], steps=variant['steps'], metric=metric,
                        n_repeats=args.n_repeats, n_splits=args.n_splits, **row.to_dict()))
                if variant['name'] == 'full':
                    baseline = predictions
                    baseline_audit.extend(dict(sex=sex, model=model_name, **row)
                                          for row in archive_agreement(runs, variant, model_name, y))
                elif baseline is not None and args.mode != 'shap':
                    effect = compare_models({'variant': predictions, 'full': baseline}, y, ['uar'],
                        n_boot=args.n_boot, n_perm=args.n_perm, seed=args.seed)
                    effect.insert(0, 'variant', variant['name'])
                    effect.insert(0, 'model', model_name)
                    effect.insert(0, 'sex', sex)
                    effects.append(effect)
                if variant['name'] in ('full', 'no_age'):
                    strata.extend(dict(sex=sex, model=model_name, variant=variant['name'], **row)
                                  for row in age_strata(predictions, X, y, names, args))
                if not args.no_shap and model_name in args.shap_models and variant['name'] in args.shap_variants:
                    # --mode summarize intentionally requires all requested SHAP files.
                    if args.mode in ('all', 'shap', 'summarize'):
                        feature, pairs, mc, folds, stats = summarize_shap(sex, model_name, variant, args)
                        shap_features.append(feature); shap_pairs.append(pairs)
                        shap_mc.extend(mc); shap_folds.extend(folds); shap_summary.append(stats)
    report = args.output_root / 'analysis' / digest(arguments)[:16]
    report.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(report / 'performance.csv', index=False)
    pd.DataFrame(strata).to_csv(report / 'age_strata.csv', index=False)
    pd.DataFrame(baseline_audit).to_csv(report / 'baseline_archive_agreement.csv', index=False)
    if effects:
        combined = pd.concat(effects, ignore_index=True)
        combined['p_holm'] = holm_adjust(combined.p_permutation)
        combined['significant_holm'] = combined.p_holm <= .05
        combined['holm_family_size'] = len(combined)
        combined.to_csv(report / 'paired_uar_changes.csv', index=False)
    if shap_features:
        pd.concat(shap_features).to_csv(report / 'shap_feature_stability.csv', index=False)
        pd.concat(shap_pairs).to_csv(report / 'shap_fold_pairs.csv', index=False)
        pd.DataFrame(shap_mc).to_csv(report / 'shap_monte_carlo_pairs.csv', index=False)
        pd.DataFrame(shap_folds).to_csv(report / 'shap_fold_importance.csv', index=False)
        pd.DataFrame(shap_summary).to_csv(report / 'shap_stability_summary.csv', index=False)
    if not args.no_plots:
        write_plots(report)
    (report / 'protocol.json').write_text(json.dumps(dict(plan=plan,
        actual_runtime=runtime, actual_device=None if args.mode == 'summarize' else args.device,
        cached_training_devices=sorted(CACHED_TRAINING_DEVICES),
        cache_provenance_differences=list(PROVENANCE_DRIFTS.values()),
        holm_family_size=sum(len(t) for t in effects),
        inference='Exploratory recording-level, fixed steps; no new model selection; fold ranks are descriptive.'),
        indent=2, allow_nan=False) + '\n')
    if args.mode == 'verify':
        if not baseline_audit or any(row['status'] != 'match' for row in baseline_audit):
            raise RuntimeError(f'Baseline archive verification failed; inspect {report / "baseline_archive_agreement.csv"}')
        print(f'VERIFIED: {len(baseline_audit)} baseline folds exactly match the archive.', flush=True)
    (args.output_root / 'last_report.json').write_text(json.dumps(
        dict(path=str(report.resolve()), mode=args.mode, selectors=arguments), indent=2) + '\n')
    print(f'Complete: {report}', flush=True)
    return pd.DataFrame(summary_rows)


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--mode', choices=['plan', 'verify', 'all', 'ablation', 'shap', 'summarize'], default='all')
    parser.add_argument('--no-shap', action='store_true', help='skip SHAP during all/summarize')
    parser.add_argument('--no-plots', action='store_true', help='write numerical tables only')
    parser.add_argument('--sex', nargs='+', choices=['men', 'women'], default=['men', 'women'])
    parser.add_argument('--models', nargs='+', choices=['kan', 'mlp'], default=['kan', 'mlp'])
    parser.add_argument('--factors', nargs='+', choices=FACTORS, default=list(FACTORS))
    parser.add_argument('--manifest', type=Path, default=ROOT / 'HISS--KAN/revision_generated/selected_models.json')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'training_data')
    parser.add_argument('--features-csv', type=Path, default=ROOT / 'features.csv')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'results_ablation_shap_stability')
    parser.add_argument('--n-repeats', type=positive_int, default=10)
    parser.add_argument('--n-splits', type=positive_int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=positive_int, help='diagnostic override; default: frozen manuscript step')
    parser.add_argument('--grid-json', type=Path, help='JSON overrides of the KAN OAT factor values')
    parser.add_argument('--n-boot', type=positive_int, default=2000)
    parser.add_argument('--n-perm', type=positive_int, default=10000)
    parser.add_argument('--age-bins', nargs='+', type=float, default=[18., 40., 60., 120.])
    parser.add_argument('--min-stratum-class', type=positive_int, default=10)
    parser.add_argument('--shap-models', nargs='+', choices=['kan', 'mlp'], default=['kan'])
    parser.add_argument('--shap-variants', nargs='+', choices=['full', 'no_age'], default=['full', 'no_age'])
    parser.add_argument('--shap-output', choices=['margin', 'probability'], default='margin')
    parser.add_argument('--background-size', type=positive_int, default=256)
    parser.add_argument('--shap-samples', type=positive_int, default=200)
    parser.add_argument('--shap-batch-size', type=positive_int, default=50)
    parser.add_argument('--explanation-repeats', type=positive_int, default=3)
    parser.add_argument('--max-explain', type=positive_int, help='diagnostic held-out subsample; default: all')
    parser.add_argument('--top-k', type=positive_int, default=5)
    parser.add_argument('--threads', type=positive_int, default=1)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='cuda',
                        help='CUDA reproduces manuscript initialization; cpu/auto are explicit alternatives. Ignored for summary-only loading.')
    return parser.parse_args(argv)


if __name__ == '__main__':
    main(parse_args())
