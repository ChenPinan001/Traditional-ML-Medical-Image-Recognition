"""图像预处理与肺野 ROI（region of interest）提取。

本模块是整条流水线的数据入口，职责包括：

1. 扫描 ``data/raw`` 下的胸片目录，生成样本清单 ``data/sample_list.csv``；
2. 读取图像并灰度化、尺寸归一化、CLAHE 局部对比度增强；
3. 用多阈值 Otsu + 连通域分析定位双侧肺野，裁剪并归一化到固定大小，
   供后续特征提取复用；
4. 生成预处理示意图（原图 / 肺野掩膜 / ROI）；
5. ``--demo`` 模式可合成一批“胸片风格”的演示图像，便于在没有真实数据时
   跑通全流程。

推荐的真实数据目录结构（Kaggle Chest X-Ray Images (Pneumonia)）::

    data/raw/chest_xray/
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    └── test/
        ├── NORMAL/
        └── PNEUMONIA/

用法::

    python src/preprocess.py --build-list      # 从真实数据构建样本清单
    python src/preprocess.py --check           # 生成预处理示意图
    python src/preprocess.py --demo            # 生成演示数据并构建清单
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import color, exposure, filters, io, measure, morphology, transform, util

# --------------------------------------------------------------------------- #
# 路径与常量
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:  # 允许以 ``python src/xxx.py`` 方式直接运行
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DEMO_DIR = DATA_DIR / "demo"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "models"
REPORT_DIR = PROJECT_ROOT / "report"

SAMPLE_LIST_PATH = DATA_DIR / "sample_list.csv"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
IMAGE_SIZE = 256          # 预处理阶段统一缩放到的边长
ROI_SIZE = 224            # 肺野 ROI 输出边长
LABEL_TO_DIAGNOSIS = {0: "NORMAL", 1: "PNEUMONIA"}
DIAGNOSIS_TO_LABEL = {value: key for key, value in LABEL_TO_DIAGNOSIS.items()}

LOGGER = logging.getLogger("lung.preprocess")


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class PreparedImage:
    """一张胸片的预处理结果。"""

    roi: np.ndarray                 # (ROI_SIZE, ROI_SIZE) float32，取值 [0, 1]
    mask: np.ndarray                # ROI 坐标系下的肺野掩膜（bool）
    mask_source: np.ndarray         # 统一尺寸坐标系下的肺野掩膜（bool）
    bbox: tuple[int, int, int, int]  # (row_min, row_max, col_min, col_max)，右下开区间
    shape_features: dict[str, float]


# --------------------------------------------------------------------------- #
# 基础 IO / 尺寸处理
# --------------------------------------------------------------------------- #
def ensure_directories() -> None:
    """创建项目运行所需的输出目录（幂等）。"""
    for directory in (DATA_DIR, RAW_DIR, OUTPUT_DIR, FIG_DIR, MODEL_DIR, REPORT_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def read_grayscale(path: str | Path) -> np.ndarray:
    """读取任意格式胸片并转为 float32 灰度图，取值 [0, 1]。"""
    image = io.imread(path)
    image = util.img_as_float(image)
    if image.ndim == 3:
        if image.shape[2] == 4:          # RGBA：丢弃 alpha 通道
            image = image[..., :3]
        image = color.rgb2gray(image)
    return np.ascontiguousarray(image, dtype=np.float32)


def _resize(image: np.ndarray, size: int) -> np.ndarray:
    """无插值伪影地缩放到 ``size × size``。"""
    resized = transform.resize(
        image, (size, size), anti_aliasing=True, preserve_range=True
    )
    return resized.astype(np.float32)


# --------------------------------------------------------------------------- #
# 肺野 ROI
# --------------------------------------------------------------------------- #
def _central_mask(shape: tuple[int, int]) -> np.ndarray:
    """兜底掩膜：取图像中央 80% 区域，保证 ROI 不会退化。"""
    height, width = shape
    mask = np.zeros(shape, dtype=bool)
    mask[int(0.10 * height) : int(0.90 * height), int(0.10 * width) : int(0.90 * width)] = True
    return mask


def extract_lung_mask(image: np.ndarray) -> np.ndarray:
    """基于两阶段 Otsu 的肺野分割。

    1. 第一次 Otsu 区分体外背景与躯体，填充孔洞后得到胸腔区域；
    2. 在胸腔内部再做一次 Otsu，把较暗的肺野从软组织/纵隔中分离出来；
    3. 形态学闭运算后保留面积最大的两个连通域（左右肺）。

    这种“先定位躯体、再找暗区”的策略比直接对整幅图做三分类更稳健，
    可避免把体外背景或大片软组织误当成肺野。
    """
    height, width = image.shape
    blurred = filters.gaussian(image, sigma=2.0, preserve_range=True)

    try:
        body_threshold = filters.threshold_otsu(blurred)
    except ValueError:  # 图像近似常数，无法分割
        return _central_mask((height, width))

    body = blurred > body_threshold
    body = morphology.closing(body, morphology.disk(8))
    body = ndi.binary_fill_holes(body)

    labels = measure.label(body)
    if labels.max() == 0:
        return _central_mask((height, width))
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    body = labels == int(sizes.argmax())

    if not 0.05 <= body.mean() <= 0.95:
        return _central_mask((height, width))

    # 胸腔内部的第二次 Otsu：肺野（含气）明显暗于软组织与纵隔
    try:
        lung_threshold = filters.threshold_otsu(blurred[body])
    except ValueError:
        lung_threshold = float(np.percentile(blurred[body], 25))

    candidate = body & (blurred <= lung_threshold)
    candidate = morphology.closing(candidate, morphology.disk(4))
    candidate = ndi.binary_fill_holes(candidate)

    regions = sorted(
        measure.regionprops(measure.label(candidate, connectivity=2)),
        key=lambda region: region.area,
        reverse=True,
    )
    regions = [
        region
        for region in regions
        if 0.003 * height * width <= region.area <= 0.35 * height * width
    ][:2]

    if not regions:
        return _central_mask((height, width))

    labels = measure.label(candidate, connectivity=2)
    mask = np.isin(labels, [region.label for region in regions])
    mask = morphology.closing(mask, morphology.disk(5))
    mask = ndi.binary_fill_holes(mask)

    # 质量检查：面积或外接框明显异常时使用兜底掩膜
    area_ratio = float(mask.mean())
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if (
        not 0.02 <= area_ratio <= 0.55
        or rows.size == 0
        or cols.size == 0
        or (rows[-1] - rows[0] + 1) < 0.15 * height
        or (cols[-1] - cols[0] + 1) < 0.20 * width
    ):
        return _central_mask((height, width))
    return mask


def _mask_bbox(mask: np.ndarray, margin: float = 0.06) -> tuple[int, int, int, int]:
    """计算掩膜外接框（含边距），返回右下开区间坐标。"""
    height, width = mask.shape
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    row_min, row_max = int(rows[0]), int(rows[-1]) + 1
    col_min, col_max = int(cols[0]), int(cols[-1]) + 1

    pad_y = max(2, int((row_max - row_min) * margin))
    pad_x = max(2, int((col_max - col_min) * margin))
    return (
        max(0, row_min - pad_y),
        min(height, row_max + pad_y),
        max(0, col_min - pad_x),
        min(width, col_max + pad_x),
    )


def _shape_features(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> dict[str, float]:
    """描述肺野形状与对称性的低维特征。"""
    height, width = mask.shape
    total = float(mask.sum()) or 1.0
    left = float(mask[:, : width // 2].sum())
    right = total - left
    rows, cols = np.nonzero(mask)
    row_min, row_max, col_min, col_max = bbox
    bbox_height = max(1, row_max - row_min)
    bbox_width = max(1, col_max - col_min)

    return {
        "shape_lung_area_ratio": total / (height * width),
        "shape_bbox_width_ratio": bbox_width / width,
        "shape_bbox_height_ratio": bbox_height / height,
        "shape_bbox_aspect": bbox_width / bbox_height,
        "shape_left_area_ratio": left / total,
        "shape_right_area_ratio": right / total,
        "shape_asymmetry": abs(left - right) / total,
        "shape_centroid_x": float(cols.mean() / width) if cols.size else 0.5,
        "shape_centroid_y": float(rows.mean() / height) if rows.size else 0.5,
    }


def prepare_image(path: str | Path, roi_size: int = ROI_SIZE) -> PreparedImage:
    """读取单张胸片，完成肺野分割、裁剪、缩放与 CLAHE 增强。"""
    source = _resize(read_grayscale(path), IMAGE_SIZE)
    mask = extract_lung_mask(source)

    bbox = _mask_bbox(mask)
    row_min, row_max, col_min, col_max = bbox
    if row_max - row_min < 16 or col_max - col_min < 16:
        mask = _central_mask(source.shape)
        bbox = _mask_bbox(mask)
        row_min, row_max, col_min, col_max = bbox

    roi = source[row_min:row_max, col_min:col_max]
    roi = _resize(roi, roi_size)
    # CLAHE：抑制不同设备的曝光差异，突出肺纹理
    roi = exposure.equalize_adapthist(roi, kernel_size=8, clip_limit=0.02)
    roi = np.clip(roi, 0.0, 1.0).astype(np.float32)

    mask_roi = _resize(mask.astype(np.float32), roi_size) > 0.5
    return PreparedImage(
        roi=roi,
        mask=mask_roi,
        mask_source=mask,
        bbox=bbox,
        shape_features=_shape_features(mask, bbox),
    )


# --------------------------------------------------------------------------- #
# 样本清单
# --------------------------------------------------------------------------- #
def _iter_class_folder(folder: Path, label: int) -> Iterable[dict[str, Any]]:
    if not folder.is_dir():
        return
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield {"path": path, "label": label}


def _collect_split(root: Path, split: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for class_name, label in (("NORMAL", 0), ("PNEUMONIA", 1)):
        items.extend(_iter_class_folder(root / split / class_name, label))
    return items


def _collect_flat(root: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for class_name, label in (("NORMAL", 0), ("PNEUMONIA", 1)):
        items.extend(_iter_class_folder(root / class_name, label))
    return items


def _looks_like_dataset(path: Path) -> bool:
    has_split = (path / "train" / "NORMAL").is_dir() or (path / "train" / "PNEUMONIA").is_dir()
    has_flat = (path / "NORMAL").is_dir() or (path / "PNEUMONIA").is_dir()
    return has_split or has_flat


def locate_dataset_root(explicit: str | Path | None = None) -> Path | None:
    """按常见目录约定定位数据集根目录。"""
    if explicit is not None:
        path = Path(explicit)
        return path if path.is_dir() else None

    candidates = [
        RAW_DIR / "chest_xray" / "chest_xray",
        RAW_DIR / "chest_xray",
        RAW_DIR / "chest-xray",
        RAW_DIR,
    ]
    for candidate in candidates:
        if candidate.is_dir() and _looks_like_dataset(candidate):
            return candidate
    return None


def _stratified_split(
    items: list[dict[str, Any]], test_ratio: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按标签分层的随机拆分（不依赖 sklearn，便于清单阶段使用）。"""
    rng = np.random.default_rng(seed)
    positives = [item for item in items if item["label"] == 1]
    negatives = [item for item in items if item["label"] == 0]
    held_out: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []
    for group in (positives, negatives):
        order = rng.permutation(len(group))
        n_hold = int(round(len(group) * test_ratio))
        held_indices = set(order[:n_hold].tolist())
        for index, item in enumerate(group):
            (held_out if index in held_indices else kept).append(item)
    kept.sort(key=lambda item: str(item["path"]))
    held_out.sort(key=lambda item: str(item["path"]))
    return kept, held_out


def _relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def build_sample_list(
    dataset_root: str | Path | None = None,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """扫描数据目录、划分 train/val/test 并写入 ``data/sample_list.csv``。"""
    root = Path(dataset_root) if dataset_root is not None else locate_dataset_root()
    if root is None or not root.is_dir():
        raise FileNotFoundError(
            "未找到胸片数据。请把 Kaggle Chest X-Ray 数据放到 data/raw/chest_xray/ 下，"
            "或先运行 python src/preprocess.py --demo 生成演示数据。"
        )

    train_items = _collect_split(root, "train")
    test_items = _collect_split(root, "test")
    val_items = _collect_split(root, "val")

    if not train_items:  # 扁平结构：NORMAL/ PNEUMONIA/ 直接位于根目录
        flat_items = _collect_flat(root)
        if not flat_items:
            raise FileNotFoundError(f"{root} 中未找到 NORMAL / PNEUMONIA 图像目录。")
        train_items, test_items = _stratified_split(flat_items, test_ratio=0.2, seed=seed)

    if not test_items:  # 只有 train：切出 20% 作为测试集
        train_items, test_items = _stratified_split(train_items, test_ratio=0.2, seed=seed)

    if len(val_items) < 30:  # 官方 val 仅 16 张，不足以评估，改为从 train 中分层切分
        train_items, val_items = _stratified_split(train_items, test_ratio=val_ratio, seed=seed)

    records: list[dict[str, Any]] = []
    for split, items in (("train", train_items), ("val", val_items), ("test", test_items)):
        for item in items:
            records.append(
                {
                    "image_path": _relative_path(Path(item["path"])),
                    "label": int(item["label"]),
                    "split": split,
                }
            )

    frame = pd.DataFrame.from_records(records)
    frame["_split_order"] = frame["split"].map({"train": 0, "val": 1, "test": 2})
    frame = (
        frame.sort_values(["_split_order", "label", "image_path"])
        .drop(columns="_split_order")
        .reset_index(drop=True)
    )
    frame.insert(0, "sample_id", [f"S{index:05d}" for index in range(1, len(frame) + 1)])
    frame["diagnosis"] = frame["label"].map(LABEL_TO_DIAGNOSIS)
    frame = frame[["sample_id", "image_path", "label", "diagnosis", "split"]]

    SAMPLE_LIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(SAMPLE_LIST_PATH, index=False, encoding="utf-8")
    LOGGER.info("样本清单已写入 %s（共 %d 张）", SAMPLE_LIST_PATH, len(frame))
    LOGGER.info(
        "划分：train=%d / val=%d / test=%d；肺炎占比 %.1f%%",
        (frame["split"] == "train").sum(),
        (frame["split"] == "val").sum(),
        (frame["split"] == "test").sum(),
        100.0 * frame["label"].mean(),
    )
    return frame


def load_sample_list() -> pd.DataFrame:
    if not SAMPLE_LIST_PATH.exists():
        raise FileNotFoundError(
            f"{SAMPLE_LIST_PATH} 不存在，请先运行 python src/preprocess.py --build-list 或 --demo。"
        )
    return pd.read_csv(SAMPLE_LIST_PATH, dtype={"sample_id": str})


# --------------------------------------------------------------------------- #
# 合成演示数据（无真实数据时用于跑通流程）
# --------------------------------------------------------------------------- #
def _synthetic_chest_xray(
    rng: np.random.Generator, pneumonia: bool, size: int = 512
) -> np.ndarray:
    """生成一张“胸片风格”的灰度图像：体廓 + 纵隔 + 双侧肺野 (+ 渗出影)。"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    image = np.full((size, size), 0.05, dtype=np.float32)

    # 体廓（椭圆），自上而下略变亮
    body = (((yy - 0.53 * size) / (0.46 * size)) ** 2 + ((xx - 0.50 * size) / (0.37 * size)) ** 2) <= 1.0
    image[body] = 0.42 + 0.10 * (yy[body] / size) + rng.normal(0.0, 0.012, body.sum())

    # 纵隔 / 脊柱
    spine = body & (np.abs(xx - 0.50 * size) < 0.045 * size)
    image[spine] += 0.18

    # 横膈
    image[body & (yy > 0.72 * size)] += 0.10

    # 双侧肺野（较暗、带纹理）
    lungs = np.zeros((size, size), dtype=bool)
    for sign in (-1.0, 1.0):
        lung = (
            ((yy - 0.44 * size) / (0.27 * size)) ** 2
            + ((xx - (0.50 * size + sign * 0.17 * size)) / (0.115 * size)) ** 2
        ) <= 1.0
        lungs |= lung
        texture = rng.normal(0.0, 0.022, size=(size, size)).astype(np.float32)
        image[lung] = 0.17 + texture[lung]

    # 肋骨：轻微的正弦条带
    image[body] += (0.018 * np.sin(yy[body] / size * np.pi * 22)).astype(np.float32)

    # 肺炎：肺野内斑片状高密度渗出影
    if pneumonia:
        for _ in range(int(rng.integers(2, 5))):
            center_y = rng.uniform(0.32, 0.62) * size
            offset = rng.choice([-1.0, 1.0])
            center_x = 0.50 * size + offset * rng.uniform(0.10, 0.24) * size
            sigma = rng.uniform(0.035, 0.075) * size
            blob = np.exp(
                -(((yy - center_y) ** 2 + (xx - center_x) ** 2) / (2.0 * sigma**2))
            ).astype(np.float32)
            image[lung] += blob[lung] * rng.uniform(0.10, 0.24)

    image = filters.gaussian(image, sigma=1.2, preserve_range=True)
    image += rng.normal(0.0, 0.008, size=(size, size))
    image = np.clip(image, 0.0, 1.0)
    return util.img_as_ubyte(image)


def create_demo_dataset(
    n_train_normal: int = 110,
    n_train_pneumonia: int = 130,
    n_test_normal: int = 30,
    n_test_pneumonia: int = 30,
    seed: int = 42,
) -> Path:
    """生成合成演示数据集，返回其根目录 ``data/demo/chest_xray``。"""
    root = DEMO_DIR / "chest_xray"
    if root.exists():
        shutil.rmtree(root)

    rng = np.random.default_rng(seed)
    plan = [
        ("train", "NORMAL", n_train_normal),
        ("train", "PNEUMONIA", n_train_pneumonia),
        ("test", "NORMAL", n_test_normal),
        ("test", "PNEUMONIA", n_test_pneumonia),
    ]
    for split, class_name, count in plan:
        folder = root / split / class_name
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            image = _synthetic_chest_xray(rng, pneumonia=class_name == "PNEUMONIA")
            io.imsave(folder / f"{class_name.lower()}_{index:03d}.png", image, check_contrast=False)

    LOGGER.info("已生成合成演示数据：%s", root)
    LOGGER.info("注意：演示数据仅用于验证代码流程，不能代表真实临床性能。")
    return root


# --------------------------------------------------------------------------- #
# 可视化
# --------------------------------------------------------------------------- #
def _setup_matplotlib() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def plot_class_distribution(frame: pd.DataFrame) -> None:
    """绘制各划分内两类样本数量。"""
    _setup_matplotlib()
    import matplotlib.pyplot as plt

    counts = (
        frame.assign(diagnosis=frame["label"].map(LABEL_TO_DIAGNOSIS))
        .groupby(["split", "diagnosis"])
        .size()
        .unstack(fill_value=0)
        .reindex(["train", "val", "test"])
    )
    axes = counts.plot(
        kind="bar",
        color=["#4C78A8", "#E45756"],
        figsize=(6.4, 4.0),
        width=0.65,
    )
    axes.set_title("数据划分与类别分布")
    axes.set_xlabel("划分")
    axes.set_ylabel("样本数")
    axes.set_xticklabels(["训练集", "验证集", "测试集"], rotation=0)
    axes.legend(["正常", "肺炎"])
    for container in axes.containers:
        axes.bar_label(container, fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "class_distribution.png", dpi=160)
    plt.close()


def visualize_preprocessing(n_samples: int = 6, seed: int = 42) -> None:
    """抽取若干样本，展示原图、肺野掩膜与 ROI。"""
    _setup_matplotlib()
    import matplotlib.pyplot as plt

    frame = load_sample_list()
    picks: list[pd.Series] = []
    for split in ("train", "test"):
        for label in (0, 1):
            subset = frame[(frame["split"] == split) & (frame["label"] == label)]
            if not subset.empty:
                picks.append(subset.sample(1, random_state=seed).iloc[0])
            if len(picks) >= n_samples:
                break
        if len(picks) >= n_samples:
            break

    figure, axes = plt.subplots(len(picks), 3, figsize=(10.5, 2.9 * len(picks)))
    if len(picks) == 1:
        axes = np.array([axes])

    for row, record in enumerate(picks):
        path = PROJECT_ROOT / record["image_path"]
        source = _resize(read_grayscale(path), IMAGE_SIZE)
        prepared = prepare_image(path)

        axes[row, 0].imshow(source, cmap="gray")
        axes[row, 0].set_title(f"原图（{record['diagnosis']}）", fontsize=10)

        axes[row, 1].imshow(source, cmap="gray")
        axes[row, 1].imshow(prepared.mask_source, cmap="autumn", alpha=0.35)
        axes[row, 1].set_title("肺野分割", fontsize=10)

        axes[row, 2].imshow(prepared.roi, cmap="gray")
        axes[row, 2].set_title("裁剪 + CLAHE", fontsize=10)

        for column in range(3):
            axes[row, column].axis("off")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "sample_preprocessing.png", dpi=160)
    plt.close()
    LOGGER.info("预处理示意图已保存到 %s", FIG_DIR / "sample_preprocessing.png")


# --------------------------------------------------------------------------- #
# 命令行入口
# --------------------------------------------------------------------------- #
def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    parser = argparse.ArgumentParser(description="胸片预处理与样本清单构建")
    parser.add_argument("--build-list", action="store_true", help="扫描 data/raw 构建 sample_list.csv")
    parser.add_argument("--demo", action="store_true", help="生成合成演示数据并构建样本清单")
    parser.add_argument("--check", action="store_true", help="生成预处理示意图")
    parser.add_argument("--data-root", type=str, default=None, help="自定义数据集根目录")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="验证集比例")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    ensure_directories()

    if args.demo:
        root = create_demo_dataset(seed=args.seed)
        frame = build_sample_list(dataset_root=root, val_ratio=args.val_ratio, seed=args.seed)
        plot_class_distribution(frame)
        visualize_preprocessing(seed=args.seed)
        return 0

    if args.build_list or not SAMPLE_LIST_PATH.exists():
        frame = build_sample_list(
            dataset_root=args.data_root, val_ratio=args.val_ratio, seed=args.seed
        )
        plot_class_distribution(frame)
    else:
        LOGGER.info("样本清单已存在：%s（使用 --build-list 可重新生成）", SAMPLE_LIST_PATH)

    if args.check:
        visualize_preprocessing(seed=args.seed)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
