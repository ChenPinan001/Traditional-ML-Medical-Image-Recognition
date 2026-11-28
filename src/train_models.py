"""四模型训练与验证。

使用 ``outputs/feature.csv`` 中提取好的特征，训练并比较四个模型：

1. 逻辑回归（Logistic Regression）
2. RBF 核支持向量机（SVM）
3. 随机森林（Random Forest）
4. 直方图梯度提升树（HistGradientBoosting）

每个模型统一封装为 ``StandardScaler → SelectKBest(f_classif) → 分类器`` 流水线，
在训练集上做 5 折分层交叉验证，并在验证集上评估；模型保存到 ``outputs/models/``。

用法::

    python src/train_models.py --folds 5 --k 300
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import MODEL_DIR, OUTPUT_DIR  # noqa: E402

FEATURE_PATH = OUTPUT_DIR / "feature.csv"
SUMMARY_PATH = MODEL_DIR / "training_summary.json"
CV_PATH = MODEL_DIR / "cv_results.csv"
META_COLUMNS = ["sample_id", "image_path", "label", "diagnosis", "split"]

LOGGER = logging.getLogger("lung.train")


def load_feature_table() -> tuple[pd.DataFrame, list[str]]:
    """读取特征表，返回 (DataFrame, 特征列名)。"""
    if not FEATURE_PATH.exists():
        raise FileNotFoundError(
            f"{FEATURE_PATH} 不存在，请先运行 python src/extract_features.py。"
        )
    frame = pd.read_csv(FEATURE_PATH)
    feature_columns = [
        column
        for column in frame.columns
        if column not in META_COLUMNS and pd.api.types.is_numeric_dtype(frame[column])
    ]
    # 去掉方差为 0 的特征，避免 SelectKBest 出现除零告警
    feature_columns = [
        column for column in feature_columns if float(frame[column].std(ddof=0)) > 0.0
    ]
    if not feature_columns:
        raise ValueError("特征表里没有可用的数值特征。")
    return frame, feature_columns


def positive_scores(model: Pipeline, features: np.ndarray) -> np.ndarray:
    """统一取“肺炎”类别的分数（概率或决策值）。"""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    return model.decision_function(features)


def binary_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """二分类常用指标（阈值可调）。"""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "average_precision": float(average_precision_score(y_true, y_score)),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def build_models(seed: int, k: int) -> dict[str, Pipeline]:
    """四个模型共享同一套预处理，只在分类器上不同。"""

    def make_pipeline(classifier) -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("select", SelectKBest(score_func=f_classif, k=k)),
                ("clf", classifier),
            ]
        )

    return {
        "logistic_regression": make_pipeline(
            LogisticRegression(
                C=1.0, max_iter=3000, solver="lbfgs", class_weight="balanced", random_state=seed
            )
        ),
        "svm_rbf": make_pipeline(
            SVC(
                C=1.0,
                kernel="rbf",
                gamma="scale",
                probability=True,
                class_weight="balanced",
                random_state=seed,
            )
        ),
        "random_forest": make_pipeline(
            RandomForestClassifier(
                n_estimators=500,
                max_features="sqrt",
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed,
            )
        ),
        "hist_gradient_boosting": make_pipeline(
            HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.08,
                max_leaf_nodes=31,
                min_samples_leaf=10,
                l2_regularization=1.0,
                class_weight="balanced",
                random_state=seed,
            )
        ),
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="四模型训练与交叉验证")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--k", type=int, default=300, help="SelectKBest 保留的特征数上限")
    args = parser.parse_args(argv)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    frame, feature_columns = load_feature_table()

    train_frame = frame[frame["split"] == "train"].reset_index(drop=True)
    val_frame = frame[frame["split"] == "val"].reset_index(drop=True)
    if train_frame.empty or val_frame.empty:
        raise SystemExit("feature.csv 中缺少 train / val 划分，请检查 sample_list.csv。")

    X_train = train_frame[feature_columns].to_numpy(dtype=np.float64)
    y_train = train_frame["label"].to_numpy(dtype=int)
    X_val = val_frame[feature_columns].to_numpy(dtype=np.float64)
    y_val = val_frame["label"].to_numpy(dtype=int)

    k = min(args.k, len(feature_columns), max(30, len(train_frame) // 3))
    LOGGER.info(
        "样本：train=%d, val=%d；特征 %d 维，选择 %d 维",
        len(train_frame), len(val_frame), len(feature_columns), k,
    )

    models = build_models(args.seed, k)
    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    scoring = {"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc"}

    records: list[dict] = []
    for name, model in models.items():
        started = time.perf_counter()
        cv_result = cross_validate(
            model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1, error_score="raise"
        )
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - started

        val_metrics = binary_metrics(y_val, positive_scores(model, X_val), threshold=0.5)
        joblib.dump(model, MODEL_DIR / f"{name}.joblib")

        record = {
            "model": name,
            "cv_accuracy_mean": float(cv_result["test_accuracy"].mean()),
            "cv_accuracy_std": float(cv_result["test_accuracy"].std()),
            "cv_f1_mean": float(cv_result["test_f1"].mean()),
            "cv_f1_std": float(cv_result["test_f1"].std()),
            "cv_roc_auc_mean": float(cv_result["test_roc_auc"].mean()),
            "cv_roc_auc_std": float(cv_result["test_roc_auc"].std()),
            "fit_seconds": round(fit_seconds, 2),
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_roc_auc": val_metrics["roc_auc"],
        }
        records.append(record)
        LOGGER.info(
            "%-24s CV AUC=%.3f±%.3f | val AUC=%.3f F1=%.3f | %.1fs",
            name,
            record["cv_roc_auc_mean"],
            record["cv_roc_auc_std"],
            val_metrics["roc_auc"],
            val_metrics["f1"],
            fit_seconds,
        )

    results = pd.DataFrame(records).sort_values("cv_roc_auc_mean", ascending=False)
    results.to_csv(CV_PATH, index=False, encoding="utf-8")
    best_model = str(results.iloc[0]["model"])

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed,
        "folds": args.folds,
        "n_features_total": len(feature_columns),
        "n_features_selected": k,
        "n_train": int(len(train_frame)),
        "n_val": int(len(val_frame)),
        "best_model": best_model,
        "models": [
            {
                "name": record["model"],
                "cv": {
                    "accuracy": [record["cv_accuracy_mean"], record["cv_accuracy_std"]],
                    "f1": [record["cv_f1_mean"], record["cv_f1_std"]],
                    "roc_auc": [record["cv_roc_auc_mean"], record["cv_roc_auc_std"]],
                },
                "val": {key: value for key, value in record.items() if key.startswith("val_")},
                "fit_seconds": record["fit_seconds"],
            }
            for record in records
        ],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    LOGGER.info("交叉验证结果已写入 %s", CV_PATH)
    LOGGER.info("最佳模型（按 CV AUC）：%s", best_model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
