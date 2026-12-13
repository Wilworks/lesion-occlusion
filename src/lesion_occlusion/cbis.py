"""Index the Kaggle JPEG release of CBIS-DDSM mass cases.

The release keeps the official case-description CSVs, whose file paths point
at the original DICOM series, and stores each series as JPEG files in
``jpeg/<SeriesInstanceUID>/``. A series that holds a lesion mask also holds
the cropped lesion, so the mask is told apart by its size and pixel values.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

MASS_CSVS = {
    "train": "mass_case_description_train_set.csv",
    "test": "mass_case_description_test_set.csv",
}


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def _series_uid(dicom_path: str) -> str:
    parts = str(dicom_path).strip().replace("\\", "/").split("/")
    return parts[-2]


def _image_key(dicom_path: str) -> str:
    return str(dicom_path).strip().replace("\\", "/").split("/")[0]


def _series_files(jpeg_dir: Path, series_uid: str) -> list[Path]:
    return sorted((jpeg_dir / series_uid).glob("*.jpg"))


def load_mass_cases(root: Path) -> pd.DataFrame:
    """Return one row per annotated mass with its full-image and mask series."""
    frames = []
    for split, name in MASS_CSVS.items():
        df = _normalise_columns(pd.read_csv(root / "csv" / name))
        df["official_split"] = split
        frames.append(df)
    cases = pd.concat(frames, ignore_index=True)

    cases["image_key"] = cases["image_file_path"].map(_image_key)
    cases["image_series"] = cases["image_file_path"].map(_series_uid)
    cases["mask_series"] = cases["roi_mask_file_path"].map(_series_uid)
    cases["malignant"] = (cases["pathology"].str.upper() == "MALIGNANT").astype(int)
    cases["side"] = cases["left_or_right_breast"].str.upper()
    cases["view"] = cases["image_view"].str.upper()
    return cases


def _is_mask(image: np.ndarray) -> bool:
    values = np.unique(image[:: max(1, image.shape[0] // 256), :: max(1, image.shape[1] // 256)])
    return len(values) <= 8


def find_mask_file(jpeg_dir: Path, series_uid: str, full_shape: tuple[int, int]) -> Path | None:
    """Pick the lesion mask out of a series that may also hold the cropped lesion."""
    candidates = _series_files(jpeg_dir, series_uid)
    best = None
    for path in candidates:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        if image.shape == full_shape and _is_mask(image):
            return path
        if image.shape == full_shape:
            best = path
    return best


def build_image_table(root: Path) -> pd.DataFrame:
    """Group masses by mammogram and resolve the JPEG files on disk.

    An image is labelled malignant if any of its masses is malignant, and its
    mask is the union of all mass masks.
    """
    root = Path(root)
    jpeg_dir = root / "jpeg"
    cases = load_mass_cases(root)

    rows = []
    for key, group in cases.groupby("image_key", sort=True):
        first = group.iloc[0]
        image_files = _series_files(jpeg_dir, first["image_series"])
        if not image_files:
            continue
        rows.append(
            {
                "image_key": key,
                "patient_id": first["patient_id"],
                "side": first["side"],
                "view": first["view"],
                "official_split": first["official_split"],
                "malignant": int(group["malignant"].max()),
                "n_masses": len(group),
                "breast_density": first.get("breast_density"),
                "assessment": int(group["assessment"].max()),
                "subtlety": int(group["subtlety"].min()),
                "image_path": str(image_files[0]),
                "mask_series": ";".join(group["mask_series"]),
            }
        )
    return pd.DataFrame(rows)


def assign_splits(table: pd.DataFrame, val_fraction: float = 0.15, seed: int = 0) -> pd.DataFrame:
    """Keep the official test set and split the official training set by patient.

    Patients who also appear in the official test set are dropped from
    training so that no woman is seen on both sides.
    """
    table = table.copy()
    test_patients = set(table.loc[table["official_split"] == "test", "patient_id"])
    train_pool = table[(table["official_split"] == "train") & ~table["patient_id"].isin(test_patients)]

    patients = train_pool.groupby("patient_id")["malignant"].max()
    rng = np.random.default_rng(seed)
    val_patients = set()
    for label in (0, 1):
        ids = patients[patients == label].index.to_numpy()
        rng.shuffle(ids)
        val_patients.update(ids[: int(round(len(ids) * val_fraction))])

    table["split"] = "excluded"
    table.loc[table["official_split"] == "test", "split"] = "test"
    table.loc[train_pool.index, "split"] = "train"
    table.loc[train_pool.index[train_pool["patient_id"].isin(val_patients)], "split"] = "val"
    return table
