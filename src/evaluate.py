"""测试集评估与错误分析。

读取 ``outputs/models/`` 中训练好的四个模型，在测试集上计算准确率、精确率、
召回率、特异性、F1、ROC-AUC 等指标，并生成：

- ``outputs/metrics.csv``                 指标汇总
- ``outputs/test_predictions.csv``        测试集逐样本预测
- ``outputs/error_cases.csv``             误判样本清单
- ``outputs/figures/*.png``               混淆矩阵、ROC、PR、指标对比、特征重要性、错例图
- ``report/report.md``                    自动生成的实验报告

阈值默认 0.5；同时在验证集上用 Youden 指数选择一档阈值，并给出对应测试指标。

用法::

    python src/evaluate.py
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import (  # noqa: E402
    FIG_DIR,
    MODEL_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT as ROOT,
    REPORT_DIR,
    prepare_image,
)
from src.train_models import binary_metrics, load_feature_table  # noqa: E402

LOGGER = logging.getLogger("lung.evaluate")
METRICS_PATH = OUTPUT_DIR / "metrics.csv"
PREDICTIONS_PATH = OUTPUT_DIR / "test_predictions.csv"
ERRORS_PATH = OUTPUT_DIR / "error_cases.csv"
SUMMARY_PATH = MODEL_DIR / "training_summary.json"
CV_PATH = MODEL_DIR / "cv_results.csv"
REPORT_PATH = REPORT_DIR / "report.md"


def _setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _tuned_threshold(y_val: np.ndarray, scores: np.ndarray) -> float:
    """在验证集上用 Youden 指数（TPR - FPR）选择阈值。"""
    fpr, tpr, thresholds = roc_curve(y_val, scores)
    finite = np.isfinite(thresholds)
    if not finite.any():
        return 0.5
    index = int(np.argmax((tpr - fpr)[finite]))
    return float(thresholds[finite][index])


def plot_confusion_matrices(metrics: dict[str, dict[str, float]], plt) -> None:
    names = list(metrics)
    figure, axes = plt.subplots(2, 2, figsize=(9.0, 8.0))
    for axis, name in zip(axes.ravel(), names):
        values = metrics[name]
        matrix = np.array([[values["tn"], values["fp"]], [values["fn"], values["tp"]]])
        axis.imshow(matrix, cmap="Blues")
        for row in range(2):
            for column in range(2):
                axis.text(
                    column,
                    row,
                    str(matrix[row, column]),
                    ha="center",
                    va="center",
                    color="white" if matrix[row, column] > matrix.max() / 2 else "#1f2937",
                    fontsize=13,
                )
        axis.set_xticks([0, 1], labels=["预测正常", "预测肺炎"])
        axis.set_yticks([0, 1], labels=["真实正常", "真实肺炎"])
        axis.set_title(f"{name}（F1={values['f1']:.3f}）", fontsize=11)
    figure.suptitle("测试集混淆矩阵（阈值 0.5）", fontsize=13)
    figure.tight_layout()
    figure.savefig(FIG_DIR / "confusion_matrices.png", dpi=160)
    plt.close(figure)


def plot_curves(
    results: dict[str, dict[str, np.ndarray]], plt, filename: str, title: str
) -> None:
    figure, axis = plt.subplots(figsize=(6.6, 5.2))
    for name, result in results.items():
        axis.plot(result["x"], result["y"], linewidth=1.8, label=result["label"])
    if filename == "roc_curves.png":
        axis.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="随机猜测")
        axis.set_xlabel("假阳性率 FPR")
        axis.set_ylabel("真阳性率 TPR")
    else:
        axis.set_xlabel("召回率 Recall")
        axis.set_ylabel("精确率 Precision")
    axis.set_title(title)
    axis.legend(fontsize=9, loc="lower right" if filename == "roc_curves.png" else "upper right")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(FIG_DIR / filename, dpi=160)
    plt.close(figure)


def plot_metric_bars(metrics: dict[str, dict[str, float]], plt) -> None:
    labels = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]
    names = list(metrics)
    positions = np.arange(len(labels))
    width = 0.8 / len(names)

    figure, axis = plt.subplots(figsize=(10.0, 4.8))
    for index, name in enumerate(names):
        values = [metrics[name][label] for label in labels]
        axis.bar(positions + index * width - 0.4 + width / 2, values, width, label=name)
    axis.set_xticks(positions, labels=["准确率", "精确率", "召回率", "特异性", "F1", "AUC"])
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel("得分")
    axis.set_title("四模型测试集指标对比（阈值 0.5）")
    axis.legend(fontsize=8, ncol=4)
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(FIG_DIR / "metrics_comparison.png", dpi=160)
    plt.close(figure)


def plot_feature_importance(model, feature_columns: list[str], plt) -> None:
    selector = model.named_steps["select"]
    classifier = model.named_steps["clf"]
    if not hasattr(classifier, "feature_importances_"):
        return
    support = selector.get_support()
    names = np.array(feature_columns)[support]
    importances = classifier.feature_importances_
    order = np.argsort(importances)[-20:][::-1]

    figure, axis = plt.subplots(figsize=(8.0, 6.0))
    axis.barh(np.arange(len(order)), importances[order][::-1], color="#4C78A8")
    axis.set_yticks(np.arange(len(order)), labels=names[order][::-1], fontsize=8)
    axis.set_xlabel("重要性")
    axis.set_title("随机森林 Top-20 特征重要性")
    figure.tight_layout()
    figure.savefig(FIG_DIR / "feature_importance.png", dpi=160)
    plt.close(figure)


def plot_error_cases(error_frame: pd.DataFrame, plt, max_cases: int = 6) -> None:
    if error_frame.empty:
        return
    subset = error_frame.head(max_cases)
    columns = 3
    rows = int(np.ceil(len(subset) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(10.0, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for axis, (_, record) in zip(axes, subset.iterrows()):
        prepared = prepare_image(ROOT / record["image_path"])
        axis.imshow(prepared.roi, cmap="gray")
        axis.set_title(
            f"{record['diagnosis']} → {record['prediction']}（p={record['score']:.2f}）",
            fontsize=9,
        )
        axis.axis("off")
    for axis in axes[len(subset) :]:
        axis.axis("off")
    figure.suptitle("错判样本示例（ROI）", fontsize=12)
    figure.tight_layout()
    figure.savefig(FIG_DIR / "error_cases.png", dpi=160)
    plt.close(figure)


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def write_report(
    metrics_frame: pd.DataFrame,
    errors: pd.DataFrame,
    summary: dict,
    cv_frame: pd.DataFrame | None,
) -> None:
    tuned = metrics_frame[metrics_frame["threshold_mode"] == "tuned"]
    baseline = metrics_frame[metrics_frame["threshold_mode"] == "0.5"]
    best_row = tuned.sort_values("roc_auc", ascending=False).iloc[0]

    metric_rows = [
        [
            row.model,
            f"{row.threshold:.2f}",
            f"{row.accuracy:.3f}",
            f"{row.precision:.3f}",
            f"{row.recall:.3f}",
            f"{row.specificity:.3f}",
            f"{row.f1:.3f}",
            f"{row.roc_auc:.3f}",
        ]
        for row in tuned.itertuples(index=False)
    ]
    baseline_rows = [
        [row.model, f"{row.accuracy:.3f}", f"{row.precision:.3f}", f"{row.recall:.3f}", f"{row.f1:.3f}"]
        for row in baseline.itertuples(index=False)
    ]

    cv_section = ""
    if cv_frame is not None and not cv_frame.empty:
        cv_rows = [
            [
                row.model,
                f"{row.cv_accuracy_mean:.3f}±{row.cv_accuracy_std:.3f}",
                f"{row.cv_f1_mean:.3f}±{row.cv_f1_std:.3f}",
                f"{row.cv_roc_auc_mean:.3f}±{row.cv_roc_auc_std:.3f}",
            ]
            for row in cv_frame.itertuples(index=False)
        ]
        cv_section = "## 4 训练集交叉验证（5 折）\n\n" + _markdown_table(
            ["模型", "Accuracy", "F1", "ROC-AUC"], cv_rows
        ) + "\n"

    false_positive = int(((errors["label"] == 0) & (errors["prediction"] == 1)).sum())
    false_negative = int(((errors["label"] == 1) & (errors["prediction"] == 0)).sum())

    content = f"""# 基于胸部 X 光的肺炎智能辅助诊断实验报告

> 本报告由 `src/evaluate.py` 自动生成于 {datetime.now().isoformat(timespec="seconds")}。

## 1 任务与数据

- 任务：胸部 X 光片二分类（NORMAL / PNEUMONIA）。
- 训练集 {summary['n_train']} 张，验证集 {summary['n_val']} 张；测试集规模见 `outputs/test_predictions.csv`。
- 预处理：灰度化、统一尺寸、三分类 Otsu 肺野分割、ROI 裁剪、CLAHE 增强。
- 特征：HOG + LBP + GLCM + 强度统计 + 肺野形状，共 {summary['n_features_total']} 维，经 `SelectKBest` 保留 {summary['n_features_selected']} 维。

## 2 模型与训练策略

四个模型均采用 `StandardScaler → SelectKBest(f_classif) → 分类器` 流水线，
使用类别权重缓解正负样本不均衡（肺炎样本约占 74%）。
以 5 折分层交叉验证的 ROC-AUC 作为模型选择依据。

{cv_section}
## 3 测试集结果

阈值 0.5 的基线结果：

{_markdown_table(["模型", "Accuracy", "Precision", "Recall", "F1"], baseline_rows)}

在验证集上用 Youden 指数选阈值后：

{_markdown_table(["模型", "阈值", "Accuracy", "Precision", "Recall", "Specificity", "F1", "AUC"], metric_rows)}

![混淆矩阵](../outputs/figures/confusion_matrices.png)

![ROC 曲线](../outputs/figures/roc_curves.png)

![PR 曲线](../outputs/figures/pr_curves.png)

![指标对比](../outputs/figures/metrics_comparison.png)

## 4 错误分析

以 AUC 最高的模型 **{best_row.model}** 为例（阈值 0.5），测试集共误判
{len(errors)} 例：假阳性 {false_positive} 例、假阴性 {false_negative} 例。

- 假阳性：正常胸片被判定为肺炎，常见于肺纹理较重、曝光不足或体位旋转的样本；
- 假阴性：病灶较小或被纵隔/横膈遮挡时容易漏诊，临床上漏诊代价更高，
  可通过降低阈值、提高召回率来权衡。

![错判样本](../outputs/figures/error_cases.png)

逐样本预测与错例清单见 `outputs/test_predictions.csv`、`outputs/error_cases.csv`。
随机森林特征重要性见 `outputs/figures/feature_importance.png`。

## 5 结论与局限

- 在测试集上，{best_row.model} 取得 AUC {best_row.roc_auc:.3f}、F1 {best_row.f1:.3f}；
  四个模型中树模型对非线性纹理更敏感，线性模型可解释性更好。
- 局限：仅使用手工特征，未利用深度卷积特征；单中心数据存在采集偏倚；
  样本不均衡与患者级划分缺失可能高估性能。
- 声明：本项目仅用于课程实验与算法验证，不能替代放射科医生的临床诊断。

## 6 复现方式

```bash
python src/preprocess.py --build-list   # 或 --demo
python src/extract_features.py
python src/train_models.py
python src/evaluate.py
```
"""
    REPORT_PATH.write_text(content, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    if not SUMMARY_PATH.exists():
        raise SystemExit("缺少 outputs/models/training_summary.json，请先运行 python src/train_models.py。")

    plt = _setup_matplotlib()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    frame, feature_columns = load_feature_table()
    test_frame = frame[frame["split"] == "test"].reset_index(drop=True)
    val_frame = frame[frame["split"] == "val"].reset_index(drop=True)
    if test_frame.empty:
        raise SystemExit("feature.csv 中没有 test 划分。")

    X_test = test_frame[feature_columns].to_numpy(dtype=np.float64)
    y_test = test_frame["label"].to_numpy(dtype=int)
    X_val = val_frame[feature_columns].to_numpy(dtype=np.float64)
    y_val = val_frame["label"].to_numpy(dtype=int)

    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    model_names = [item["name"] for item in summary["models"]]

    metrics_at_half: dict[str, dict[str, float]] = {}
    metrics_at_tuned: dict[str, dict[str, float]] = {}
    roc_results: dict[str, dict[str, np.ndarray]] = {}
    pr_results: dict[str, dict[str, np.ndarray]] = {}
    predictions = pd.DataFrame({"sample_id": test_frame["sample_id"], "image_path": test_frame["image_path"], "label": y_test})

    for name in model_names:
        model = joblib.load(MODEL_DIR / f"{name}.joblib")
        scores_test = model.predict_proba(X_test)[:, 1]
        scores_val = model.predict_proba(X_val)[:, 1]

        threshold = _tuned_threshold(y_val, scores_val)
        metrics_at_half[name] = binary_metrics(y_test, scores_test, threshold=0.5)
        metrics_at_tuned[name] = binary_metrics(y_test, scores_test, threshold=threshold)
        predictions[name] = scores_test

        fpr, tpr, _ = roc_curve(y_test, scores_test)
        roc_results[name] = {
            "x": fpr,
            "y": tpr,
            "label": f"{name}（AUC={metrics_at_half[name]['roc_auc']:.3f}）",
        }
        precision, recall, _ = precision_recall_curve(y_test, scores_test)
        pr_results[name] = {
            "x": recall,
            "y": precision,
            "label": f"{name}（AP={metrics_at_half[name]['average_precision']:.3f}）",
        }

    plot_confusion_matrices(metrics_at_half, plt)
    plot_curves(roc_results, plt, "roc_curves.png", "测试集 ROC 曲线")
    plot_curves(pr_results, plt, "pr_curves.png", "测试集 Precision-Recall 曲线")
    plot_metric_bars(metrics_at_half, plt)

    random_forest = joblib.load(MODEL_DIR / "random_forest.joblib")
    plot_feature_importance(random_forest, feature_columns, plt)

    best_name = max(metrics_at_half, key=lambda item: metrics_at_half[item]["roc_auc"])
    best_scores = predictions[best_name].to_numpy()
    best_pred = (best_scores >= 0.5).astype(int)
    error_mask = best_pred != y_test
    error_frame = pd.DataFrame(
        {
            "sample_id": test_frame["sample_id"],
            "image_path": test_frame["image_path"],
            "diagnosis": test_frame["diagnosis"],
            "label": y_test,
            "prediction": np.where(best_pred == 1, "PNEUMONIA", "NORMAL"),
            "score": best_scores,
            "model": best_name,
        }
    )[error_mask].reset_index(drop=True)
    plot_error_cases(error_frame, plt)

    rows = []
    for name in model_names:
        for mode, metrics in (("0.5", metrics_at_half[name]), ("tuned", metrics_at_tuned[name])):
            row = {"model": name, "threshold_mode": mode}
            row.update({key: value for key, value in metrics.items() if key != "threshold"})
            row["threshold"] = metrics["threshold"]
            rows.append(row)
    metrics_frame = pd.DataFrame(rows)
    metrics_frame.to_csv(METRICS_PATH, index=False, encoding="utf-8")

    predictions.to_csv(PREDICTIONS_PATH, index=False, float_format="%.4f", encoding="utf-8")
    error_frame.to_csv(ERRORS_PATH, index=False, float_format="%.4f", encoding="utf-8")

    cv_frame = pd.read_csv(CV_PATH) if CV_PATH.exists() else None
    write_report(metrics_frame, error_frame, summary, cv_frame)

    LOGGER.info("指标汇总：%s", METRICS_PATH)
    LOGGER.info("实验报告：%s", REPORT_PATH)
    LOGGER.info("按 AUC 最佳模型：%s", best_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
