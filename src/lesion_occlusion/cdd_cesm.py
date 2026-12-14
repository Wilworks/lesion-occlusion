"""Index and cache the low-energy images of CDD-CESM as an external test set.

CDD-CESM (The Cancer Imaging Archive, doi:10.7937/29kw-ae92) holds contrast-enhanced
spectral mammography from the National Cancer Institute, Cairo University. Its
low-energy images look like standard digital mammograms. Only low-energy images
with a mass and a benign or malignant label are kept, matching the CBIS-DDSM task.

Outlines were drawn with the VGG Image Annotator as polygons, ellipses or circles
and are not labelled by finding, so an image's lesion mask is the union of all its
outlines. ``--max-regions 1`` keeps only images with a single outline, where the
outline is the mass. Close-up views, in which the breast fills the frame, are
marked as excluded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .imaging import IMAGE_SIZE, prepare

ANNOTATIONS = "Radiology-manual-annotations.xlsx"
OUTLINES = "Radiology_hand_drawn_segmentations_v2.csv"
IMAGES = "low-energy"
LABEL_COLUMN = "Pathology Classification/ Follow up"
AREA_SHAPES = ("polygon", "ellipse", "circle")


def region_mask(shape: dict, height: int, width: int) -> np.ndarray:
    """Rasterise one VIA region (polygon, ellipse or circle) to a boolean mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    name = shape.get("name")
    if name == "polygon":
        points = np.stack([shape["all_points_x"], shape["all_points_y"]], axis=1).astype(np.int32)
        cv2.fillPoly(mask, [points], 1)
    elif name == "ellipse":
        angle = float(np.degrees(shape.get("theta", 0.0)))
        center = (int(round(shape["cx"])), int(round(shape["cy"])))
        axes = (int(round(shape["rx"])), int(round(shape["ry"])))
        cv2.ellipse(mask, center, axes, angle, 0, 360, 1, -1)
    elif name == "circle":
        cv2.circle(mask, (int(round(shape["cx"])), int(round(shape["cy"]))), int(round(shape["r"])), 1, -1)
    return mask > 0


def load_cases(root: Path) -> pd.DataFrame:
    """One row per low-energy image with a mass, a benign or malignant label and an outline."""
    root = Path(root)
    table = pd.read_excel(root / ANNOTATIONS, sheet_name="all")
    table.columns = [c.strip() for c in table.columns]
    table["image_key"] = table["Image_name"].astype(str).str.strip()
    table["pathology"] = table[LABEL_COLUMN].astype(str).str.strip()
    tags = table["Tags"].astype(str).str.lower()
    has_mass = tags.str.contains(r"\bmass", regex=True) & ~tags.str.contains("non mass")
    table = table[(table["Type"].astype(str).str.strip() == "DM") & has_mass & table["pathology"].isin(["Benign", "Malignant"])]

    outlines = pd.read_csv(root / OUTLINES)
    outlines["image_key"] = outlines["#filename"].str.replace(".jpg", "", regex=False).str.strip()
    outlines["shape"] = outlines["region_shape_attributes"].map(
        lambda s: json.loads(s) if isinstance(s, str) and s.strip() else {}
    )
    outlines = outlines[outlines["shape"].map(lambda s: s.get("name") in AREA_SHAPES)]
    shapes = outlines.groupby("image_key")["shape"].apply(list)

    table = table[table["image_key"].isin(shapes.index)].copy()
    table["shapes"] = table["image_key"].map(shapes)
    return pd.DataFrame(
        {
            "image_key": table["image_key"],
            "patient_id": "CDD_P" + table["Patient_ID"].astype(str),
            "side": table["Side"].astype(str).str.strip().map({"L": "LEFT", "R": "RIGHT"}),
            "view": table["View"].astype(str).str.strip(),
            "malignant": (table["pathology"] == "Malignant").astype(int),
            "breast_density": table["Breast density (ACR)"].astype(str).str.strip(),
            "n_regions": table["shapes"].map(len),
            "shapes": table["shapes"],
        }
    ).reset_index(drop=True)


CLOSE_UP_BACKGROUND = 0.03


def build_cdd_cache(
    root: Path, out_dir: Path, size: tuple[int, int] = IMAGE_SIZE, max_regions: int | None = None
) -> pd.DataFrame:
    """Write the cache; images that are close-ups or have too many outlines get split "excluded"."""
    root, out_dir = Path(root), Path(out_dir)
    for sub in ("images", "lesions", "tissue"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    rows = []
    for case in tqdm(load_cases(root).to_dict("records"), desc="CDD-CESM"):
        image = cv2.imread(str(root / IMAGES / f"{case['image_key']}.jpg"), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        height, width = image.shape
        lesion = np.zeros((height, width), dtype=bool)
        for shape in case["shapes"]:
            lesion |= region_mask(shape, height, width)
        image, lesion, tissue = prepare(image, lesion, case["side"], size)
        if not lesion.any():
            continue
        name = f"{case['image_key']}.png"
        cv2.imwrite(str(out_dir / "images" / name), image)
        cv2.imwrite(str(out_dir / "lesions" / name), lesion.astype(np.uint8) * 255)
        cv2.imwrite(str(out_dir / "tissue" / name), tissue.astype(np.uint8) * 255)
        record = {k: v for k, v in case.items() if k != "shapes"}
        background = float((image < 10).mean())
        keep = background >= CLOSE_UP_BACKGROUND and (max_regions is None or case["n_regions"] <= max_regions)
        rows.append(
            {
                **record,
                "split": "test" if keep else "excluded",
                "file": name,
                "background_fraction": background,
                "lesion_fraction": float(lesion.sum() / tissue.sum()),
            }
        )

    meta = pd.DataFrame(rows)
    meta.to_csv(out_dir / "metadata.csv", index=False)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="folder holding low-energy/ and the two annotation files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-regions", type=int, help="keep only images with at most this many outlines")
    args = parser.parse_args()
    meta = build_cdd_cache(args.root, args.out, max_regions=args.max_regions)
    test = meta[meta["split"] == "test"]
    print(f"{len(test)} test images from {test['patient_id'].nunique()} patients, "
          f"{int(test['malignant'].sum())} malignant; {len(meta) - len(test)} excluded")


if __name__ == "__main__":
    main()
