# TODO: is this still used?
"""
Script to analyze nested cross-validation results of ml_pipeline.py.

For each sex and classifier it reads results_nested/<sex>/<classifier>/nested_cv_results.csv
(5 outer folds + mean and std rows) and reports the mean and std of the outer test metrics,
together with the hyperparameters selected by the inner CV in each outer fold.
"""
from collections import Counter
from pathlib import Path

import pandas as pd

METRICS = ["accuracy", "recall", "specificity", "mcc", "gm", "uar", "bm"]

if __name__ == "__main__":
    sexes = ["women", "men"]
    results_path = Path(".", "results_nested")
    classifiers = sorted({item.name for item in results_path.glob("*/*") if item.is_dir()})
    results = {"men": [],
               "women": []}
    cls_params = {}
    for classifier in classifiers:
        for sex in sexes:
            results_file = results_path.joinpath(sex, classifier, "nested_cv_results.csv")
            if not results_file.exists():
                print(f"{classifier} {sex}: {results_file} not found (not finished yet?), skipped")
                continue
            to_process = pd.read_csv(results_file)
            folds = to_process[~to_process.outer_fold.isin(["mean", "std"])]
            mean = to_process[to_process.outer_fold == "mean"].iloc[0]
            std = to_process[to_process.outer_fold == "std"].iloc[0]

            # mean and std of the outer test metrics over the outer folds
            best = {}
            for metric in METRICS:
                best[f"mean_test_{metric}"] = float(mean[f"test_{metric}"])
                best[f"std_test_{metric}"] = float(std[f"test_{metric}"])
            best["classifier"] = classifier
            best = pd.Series(best, dtype=object).drop(["mean_test_accuracy"])
            results[sex].append(best)

            # hyperparameters selected by the inner CV in each outer fold
            cls_params[f"{classifier}_{sex}"] = list(folds.params)
            print(f"{classifier} {sex}: selected params per outer fold")
            for params, count in Counter(folds.params).most_common():
                print(f"    {count}x {params}")

    print(pd.DataFrame(results["men"]).reset_index(drop=True))
    print(pd.DataFrame(results["women"]).reset_index(drop=True))
    print(cls_params)

    pd.DataFrame(results["men"]).reset_index(drop=True).transpose().to_latex("ml_results_men.tex")
    pd.DataFrame(results["women"]).reset_index(drop=True).transpose().to_latex("ml_results_women.tex")
