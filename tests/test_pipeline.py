import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from lesion_occlusion.cbis import assign_splits, find_mask_file
from lesion_occlusion.gradcam import GradCAM, cam_ratio, cam_share, hotspot, peak_in
from lesion_occlusion.imaging import breast_mask, prepare
from lesion_occlusion.metrics import auroc_ci, paired_comparisons, summarise
from lesion_occlusion.models import build_model, target_layer
from lesion_occlusion.occlusion import dilate, random_region, standard_conditions


@pytest.fixture
def scene():
    rng = np.random.default_rng(0)
    image = np.zeros((256, 128), dtype=np.uint8)
    cv2.ellipse(image, (0, 128), (110, 120), 0, -90, 90, 140, -1)
    image = np.clip(image + rng.normal(0, 8, image.shape) * (image > 0), 0, 255).astype(np.uint8)
    lesion = np.zeros_like(image, dtype=bool)
    cv2.circle(lesion.view(np.uint8), (40, 120), 10, 1, -1)
    image[lesion] = 220
    tissue = image > 0
    return image, lesion, tissue


def test_every_condition_keeps_shape_and_hides_lesion(scene):
    image, lesion, tissue = scene
    rng = np.random.default_rng(0)
    for condition in standard_conditions():
        out = condition.apply(image, lesion, tissue, rng)
        assert out.shape == image.shape and out.dtype == np.uint8
        if condition.name.startswith(("blackout", "inpaint", "meanfill")):
            assert out[lesion].mean() < 200, condition.name


def test_random_region_avoids_lesion_and_stays_in_breast(scene):
    _, lesion, tissue = scene
    region = random_region(lesion, tissue, np.random.default_rng(1))
    assert region.sum() == lesion.sum()
    assert not (region & dilate(lesion, 10)).any()
    assert (region & tissue).sum() / region.sum() > 0.95


def test_prepare_flips_right_breast(scene):
    image, lesion, _ = scene
    flipped = image[:, ::-1].copy()
    out, mask, tissue = prepare(flipped, lesion[:, ::-1].copy(), "RIGHT", (128, 64))
    assert out.shape == (128, 64) and mask.any()
    assert out[:, :8].mean() > out[:, -8:].mean()


def test_find_mask_file_prefers_binary_full_size(tmp_path):
    series = tmp_path / "1.2.3"
    series.mkdir()
    crop = np.random.default_rng(0).integers(0, 255, (40, 40), dtype=np.uint8)
    mask = np.zeros((100, 80), dtype=np.uint8)
    mask[10:30, 10:30] = 255
    cv2.imwrite(str(series / "1-1.jpg"), crop)
    cv2.imwrite(str(series / "1-2.jpg"), mask)
    assert find_mask_file(tmp_path, "1.2.3", (100, 80)).name == "1-2.jpg"


def test_splits_are_patient_disjoint():
    table = pd.DataFrame(
        {
            "patient_id": [f"P{i // 2}" for i in range(40)] + ["P0", "P99"],
            "malignant": [i % 2 for i in range(40)] + [1, 0],
            "official_split": ["train"] * 40 + ["test", "test"],
        }
    )
    out = assign_splits(table, val_fraction=0.25)
    groups = {s: set(out.loc[out["split"] == s, "patient_id"]) for s in ("train", "val", "test")}
    assert not groups["train"] & groups["val"]
    assert not groups["train"] & groups["test"]
    assert (out.loc[out["patient_id"] == "P0", "split"].isin(["test", "excluded"])).all()


def test_metrics_and_summary():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 200)
    patients = np.arange(200) // 2
    good = labels + rng.normal(0, 0.5, 200)
    result = auroc_ci(labels, good, patients, n_boot=200)
    assert result["ci_low"] < result["auroc"] < result["ci_high"]

    frame = pd.DataFrame(
        {
            "image_key": np.tile(np.arange(200), 2),
            "patient_id": np.tile(patients, 2),
            "malignant": np.tile(labels, 2),
            "condition": ["full"] * 200 + ["blackout_m0"] * 200,
            "score": np.concatenate([good, rng.normal(0, 1, 200)]),
        }
    )
    summary = summarise(frame, n_boot=200).set_index("condition")
    assert summary.loc["blackout_m0", "delta_difference"] < 0


def test_gradcam_on_both_architectures():
    for architecture in ("resnet50", "efficientnet_b0"):
        model = build_model(architecture, pretrained=False).eval()
        cam = GradCAM(model, target_layer(model, architecture))
        scores, maps = cam(torch.randn(2, 3, 128, 64))
        assert scores.shape == (2,) and maps.shape == (2, 128, 64)
        assert maps.min() >= 0.0 and maps.max() <= 1.0


def test_breast_mask_drops_border_strip_and_keeps_fat():
    image = np.zeros((512, 256), dtype=np.uint8)
    cv2.ellipse(image, (0, 256), (200, 230), 0, -90, 90, 60, -1)
    cv2.ellipse(image, (0, 256), (90, 110), 0, -90, 90, 200, -1)
    image[:, -8:] = 250
    image[-6:, :] = 250
    mask = breast_mask(image)
    assert not mask[:, -4:].any() and not mask[-3:, 128:].any()
    assert mask[256, 150] and mask[256, 20]


def test_cam_measures_and_hotspot():
    tissue = np.ones((40, 40), dtype=bool)
    lesion = np.zeros_like(tissue)
    lesion[5:10, 5:10] = True
    cam = np.zeros((40, 40))
    cam[5:10, 5:10] = 1.0
    cam[30:35, 30:35] = 0.5
    assert cam_share(cam, lesion, tissue) == pytest.approx(25 / 37.5)
    assert cam_ratio(cam, lesion, tissue) == pytest.approx((25 / 37.5) / (25 / 1600))
    assert peak_in(cam, lesion, tissue) == 1.0
    assert np.isnan(peak_in(np.zeros((40, 40)), lesion, tissue))
    spot = hotspot(cam, tissue, lesion, 25)
    assert spot.sum() == 25 and spot[30:35, 30:35].all() and not (spot & lesion).any()


def test_random_region_respects_avoid(scene):
    _, lesion, tissue = scene
    avoid = np.zeros_like(lesion)
    avoid[:, 60:] = True
    region = random_region(lesion, tissue, np.random.default_rng(2), avoid=avoid)
    assert region.any() and not (region & avoid).any()


def test_paired_comparisons_skip_missing():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 100)
    frame = pd.DataFrame(
        {
            "image_key": np.tile(np.arange(100), 2),
            "patient_id": np.tile(np.arange(100) // 2, 2),
            "malignant": np.tile(labels, 2),
            "condition": ["a"] * 100 + ["b"] * 100,
            "score": np.concatenate([labels + rng.normal(0, 0.3, 100), rng.normal(0, 1, 100)]),
        }
    ).drop(index=[150, 151])
    out = paired_comparisons(frame, [("a", "b"), ("a", "missing")], n_boot=100)
    assert len(out) == 1 and out.iloc[0]["n_images"] == 98 and out.iloc[0]["difference"] > 0


def test_covering_disc_covers_lesion_and_hides_its_outline():
    from lesion_occlusion.occlusion import covering_disc, dilate

    lesion = np.zeros((128, 64), bool)
    lesion[40:50, 20:44] = True
    disc = covering_disc(lesion, margin=5)
    assert (dilate(lesion, 5) & ~disc).sum() == 0
    rows, cols = np.nonzero(disc)
    assert abs((rows.max() - rows.min()) - (cols.max() - cols.min())) <= 2


def test_matched_random_region_avoids_lesion_and_prefers_similar_tissue():
    from lesion_occlusion.occlusion import dilate, matched_random_region

    rng = np.random.default_rng(0)
    image = np.full((200, 100), 60, np.uint8)
    image[:, 50:] = 200
    tissue = np.ones_like(image, bool)
    lesion = np.zeros_like(tissue)
    lesion[20:30, 10:20] = True
    region = matched_random_region(lesion, lesion, tissue, image, rng, attempts=400, pool=3)
    assert region.sum() == lesion.sum()
    assert not (region & dilate(lesion, 10)).any()
    assert np.nonzero(region)[1].max() < 50


def test_summarise_handles_a_condition_with_one_class():
    from lesion_occlusion.metrics import summarise

    rows = []
    for i in range(8):
        rows.append({"image_key": f"k{i}", "patient_id": f"p{i}", "malignant": i % 2, "condition": "full", "score": i / 8})
        if i % 2 == 0:
            rows.append({"image_key": f"k{i}", "patient_id": f"p{i}", "malignant": 0, "condition": "sparse", "score": 0.5})
    table = summarise(pd.DataFrame(rows), n_boot=20).set_index("condition")
    assert np.isnan(table.loc["sparse"].get("auroc", np.nan))
    assert table.loc["full", "auroc"] == 0.625


def test_disc_per_component_and_area_matched_outline():
    from lesion_occlusion.occlusion import area_matched_outline, covering_disc

    lesion = np.zeros((300, 200), bool)
    lesion[20:30, 20:30] = True
    lesion[250:260, 150:160] = True
    disc = covering_disc(lesion, margin=5)
    assert not disc[140, 90]
    region = area_matched_outline(lesion, int(disc.sum()))
    assert region.sum() >= disc.sum()
    assert (lesion & ~region).sum() == 0
