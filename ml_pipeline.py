"""
Script that performs grid search for classical ML classifiers across various datasets
using nested cross-validation (5-fold outer CV for performance estimation, 5-fold inner CV
for hyperparameter selection by UAR). Datasets are balanced via KMeansSMOTE inside the pipeline,
so the resampling is fitted on the training part of each split only.
"""
from pathlib import Path
import pickle
import warnings
import os

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import accuracy_score, recall_score, matthews_corrcoef, balanced_accuracy_score
from sklearn.metrics import make_scorer
from imblearn.metrics import geometric_mean_score
from ml_classifier_configs import get_classifier

# setup random seed to make code reproducible
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# speedup
sklearn.set_config(
    assume_finite=False,
    skip_parameter_validation=True,
)

# specification of evaluated metrics
scoring_dict = {"mcc": make_scorer(matthews_corrcoef),
                "accuracy": make_scorer(accuracy_score),
                "recall": make_scorer(recall_score),
                "specificity": make_scorer(recall_score, pos_label=0),
                "gm": make_scorer(geometric_mean_score),
                "uar": make_scorer(balanced_accuracy_score, adjusted=False),
                "bm": make_scorer(balanced_accuracy_score, adjusted=True)}

# ignore future warnings
warnings.simplefilter(action='ignore', category=FutureWarning, )
warnings.simplefilter(action="once", category=sklearn.exceptions.ConvergenceWarning)
os.environ["PYTHONWARNINGS"] = "ignore"



N_OUTER_SPLITS = 5
N_INNER_SPLITS = 5


# pylint: disable=too-many-locals
def main(sex: str = "women",
         classifier="svm_poly"):
    """
    Main function for the classifier pipeline.

    :param sex: The sex for which the classifier is trained. Default is "women".
    :param classifier: The type of classifier to use. Default is "svm_poly".
    """
    training_data = Path(".").joinpath("training_data", sex)
    results_data = Path(".").joinpath("results_nested", sex, classifier)
    results_data.mkdir(exist_ok=True, parents=True)

    data = np.load(training_data.joinpath("datasets.npz"))
    X=data['X']
    y=data['y']

    outer_cv = StratifiedKFold(n_splits=N_OUTER_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    outer_rows = []
    for outer_idx, (outer_train_index, outer_test_index) in enumerate(outer_cv.split(X, y)):
        outer_file = results_data.joinpath(f"outer_{outer_idx + 1}.pickle")
        # resume - skip already finished outer folds
        if outer_file.exists():
            with open(outer_file, "rb") as input_file:
                outer_rows.append(pickle.load(input_file))
            continue

        X_outer_train, X_outer_test = X[outer_train_index], X[outer_test_index]
        y_outer_train, y_outer_test = y[outer_train_index], y[outer_test_index]

        pipeline, param_grid = get_classifier(classifier, random_seed=RANDOM_SEED)
        inner_cv = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True, random_state=RANDOM_SEED)

        # sklearn gridsearch with inner cross validation on the outer training part only,
        # the best params (by UAR) are refitted on the whole outer training part
        grid_search = GridSearchCV(pipeline, param_grid, cv=inner_cv, scoring=scoring_dict,
                                   n_jobs=1, refit="uar", verbose=1)
        grid_search.fit(X_outer_train, y_outer_train)

        # dump inner gridsearch results of this outer fold
        pd.DataFrame(grid_search.cv_results_).round(6)[
            ["params", "mean_test_accuracy", "std_test_accuracy", "mean_test_recall", "std_test_recall",
            "mean_test_specificity", "std_test_specificity", "mean_test_mcc", "std_test_mcc", "mean_test_gm",
            "std_test_gm", "mean_test_uar", "std_test_uar", "mean_test_bm", "std_test_bm",]].to_csv(
            results_data.joinpath(f"inner_results_outer_{outer_idx + 1}.csv"),
            index=False, header=True, encoding="utf8", lineterminator="\n")

        # evaluate the refitted best model on the held-out outer test part
        row = {"outer_fold": outer_idx + 1,
               "params": grid_search.best_params_,
               "inner_uar": round(float(grid_search.best_score_), 6)}
        for metric, scorer in scoring_dict.items():
            row[f"test_{metric}"] = round(float(scorer(grid_search.best_estimator_,
                                                        X_outer_test, y_outer_test)), 6)
        print(f"{classifier} {sex}, outer fold {outer_idx + 1}: best {row['params']} "
              f"(inner uar {row['inner_uar']}), outer test uar {row['test_uar']}")
        with open(outer_file, "wb") as output_file:
            pickle.dump(row, output_file)
        outer_rows.append(row)

    # per outer fold results + mean and std over the outer folds
    results = pd.DataFrame(outer_rows)
    metric_columns = [column for column in results.columns if column.startswith("test_")]
    summary = pd.DataFrame([
        {"outer_fold": "mean", **results[metric_columns].mean().round(6).to_dict()},
        {"outer_fold": "std", **results[metric_columns].std(ddof=0).round(6).to_dict()},
    ])
    pd.concat([results, summary], ignore_index=True).to_csv(
        results_data.joinpath("nested_cv_results.csv"),
        index=False, header=True, encoding="utf8", lineterminator="\n")
    print(f"{classifier} {sex}: nested CV uar {summary.loc[0, 'test_uar']} "
          f"+- {summary.loc[1, 'test_uar']}")


if __name__ == "__main__":
    for current_classifier in ["knn", "svm_poly", "svm_rbf", "gauss_nb", "random_forest", "adaboost"]:
        for current_sex in ["women", "men"]:
            print(f"Computing {current_classifier} for {current_sex}")
            main(current_sex, current_classifier)
