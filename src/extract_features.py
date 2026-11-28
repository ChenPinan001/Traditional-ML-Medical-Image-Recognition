"""特征提取模块。

对 ``data/sample_list.csv`` 中的每张胸片先做预处理（肺野 ROI），再提取四类特征：

- HOG：方向梯度直方图，描述肺野结构/纹理；
- LBP：局部二值模式直方图，描述细粒度肺纹理；
- GLCM：灰度共生矩阵统计量（对比度、均匀性、能量、相关性等）；
- 强度统计 + 肺野形状特征。

结果写入 ``outputs/feature.csv``，供 ``train_models.py`` / ``evaluate.py`` 使用。

用法::

    python src/extract_features.py
    python src/extract_features.py --limit 20
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.transform import resize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import (  # noqa: E402
    OUTPUT_DIR,
    SAMPLE_LIST_PATH,
    load_sample_list,
    prepare_image,
)

FEATURE_PATH = OUTPUT_DIR / "feature.csv"
META_PATH = OUTPUT_DIR / "features_meta.json"
LOGGER = logging.getLogger("lung.features")


def hog_features(roi: np.ndarray) -> dict[str, float]:
    """HOG：128×128 输入，16×16 单元，2×2 块，9 个方向，共 1764 维。"""
    small = resize(roi, (128, 128), anti_aliasing=True, preserve_range=True)
    vector = hog(
        small,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return {f"hog_{index:04d}": float(value) for index, value in enumerate(vector)}


def lbp_features(roi: np.ndarray) -> dict[str, float]:
    """LBP 均匀模式直方图：(P=8,R=1) 与 (P=16,R=2)。"""
    features: dict[str, float] = {}
    quantized = (roi * 255).astype(np.uint8)
    for radius, points, prefix in ((1, 8, "lbp8"), (2, 16, "lbp16")):
        codes = local_binary_pattern(quantized, points, radius, method="uniform")
        histogram, _ = np.histogram(codes, bins=points + 2, range=(0, points + 2))
        histogram = histogram.astype(np.float64) / max(1, histogram.sum())
        features.update(
            {f"{prefix}_{index:02d}": float(value) for index, value in enumerate(histogram)}
        )
    return features


def glcm_features(roi: np.ndarray) -> dict[str, float]:
    """GLCM：3 个距离 × 4 个方向，方向取平均后得到 15 维。"""
    quantized = np.clip((roi * 31).round(), 0, 31).astype(np.uint8)
    matrix = graycomatrix(
        quantized,
        distances=[1, 3, 5],
        angles=[0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    features: dict[str, float] = {}
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation"):
        values = graycoprops(matrix, prop)
        for index, distance in enumerate((1, 3, 5)):
            features[f"glcm_{prop}_d{distance}"] = float(values[index].mean())
    return features


def intensity_features(roi: np.ndarray) -> dict[str, float]:
    """ROI 灰度分布统计量。"""
    flat = roi.ravel()
    histogram, _ = np.histogram(flat, bins=32, range=(0.0, 1.0), density=False)
    probability = histogram / max(1, histogram.sum())
    probability = probability[probability > 0]
    return {
        "intensity_mean": float(flat.mean()),
        "intensity_std": float(flat.std()),
        "intensity_skew": float(stats.skew(flat)),
        "intensity_kurtosis": float(stats.kurtosis(flat)),
        "intensity_p05": float(np.percentile(flat, 5)),
        "intensity_p25": float(np.percentile(flat, 25)),
        "intensity_p50": float(np.percentile(flat, 50)),
        "intensity_p75": float(np.percentile(flat, 75)),
        "intensity_p95": float(np.percentile(flat, 95)),
        "intensity_entropy": float(-(probability * np.log2(probability)).sum()),
    }


def extract_one(path: Path) -> dict[str, float]:
    """单张胸片的完整特征向量。"""
    prepared = prepare_image(path)
    features: dict[str, float] = {}
    features.update(hog_features(prepared.roi))
    features.update(lbp_features(prepared.roi))
    features.update(glcm_features(prepared.roi))
    features.update(intensity_features(prepared.roi))
    features.update(prepared.shape_features)
    return features


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="胸片特征提取")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 张，便于调试")
    args = parser.parse_args(argv)

    if not SAMPLE_LIST_PATH.exists():
        raise SystemExit("缺少 data/sample_list.csv，请先运行 python src/preprocess.py --build-list 或 --demo。")

    samples = load_sample_list()
    if args.limit:
        samples = samples.head(args.limit)

    rows: list[dict[str, float | str]] = []
    failed: list[str] = []
    for position, record in enumerate(samples.itertuples(index=False), start=1):
        try:
            features = extract_one(PROJECT_ROOT / record.image_path)
        except Exception as error:  # 单张损坏不应中断整批
            failed.append(f"{record.sample_id}: {error}")
            LOGGER.warning("跳过 %s（%s）", record.sample_id, error)
            continue
        rows.append(
            {
                "sample_id": record.sample_id,
                "image_path": record.image_path,
                "label": int(record.label),
                "diagnosis": record.diagnosis,
                "split": record.split,
                **features,
            }
        )
        if position % 25 == 0 or position == len(samples):
            LOGGER.info("已处理 %d / %d 张", position, len(samples))

    if not rows:
        raise SystemExit("没有成功提取任何特征，请检查数据与依赖。")

    frame = pd.DataFrame(rows)
    frame.to_csv(FEATURE_PATH, index=False, float_format="%.6g", encoding="utf-8")
    LOGGER.info("特征矩阵已保存：%s（%d 行 × %d 列）", FEATURE_PATH, *frame.shape)

    feature_columns = [column for column in frame.columns if column.startswith(("hog_", "lbp", "glcm_", "intensity_", "shape_"))]
    meta = {
        "n_samples": int(len(frame)),
        "n_features": len(feature_columns),
        "groups": {
            "hog": sum(column.startswith("hog_") for column in feature_columns),
            "lbp": sum(column.startswith("lbp") for column in feature_columns),
            "glcm": sum(column.startswith("glcm_") for column in feature_columns),
            "intensity": sum(column.startswith("intensity_") for column in feature_columns),
            "shape": sum(column.startswith("shape_") for column in feature_columns),
        },
        "failed": failed,
    }
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("特征分组：%s", meta["groups"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
