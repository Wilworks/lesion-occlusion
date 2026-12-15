"""Test-time interventions that hide or isolate the lesion.

Every function takes a uint8 image, a boolean lesion mask and a boolean
breast-tissue mask of the same shape, and returns a new uint8 image.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np


def dilate(mask: np.ndarray, margin: int) -> np.ndarray:
    if margin <= 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def blackout(image: np.ndarray, region: np.ndarray) -> np.ndarray:
    out = image.copy()
    out[region] = 0
    return out


def mean_fill(image: np.ndarray, region: np.ndarray, tissue: np.ndarray) -> np.ndarray:
    out = image.copy()
    surround = tissue & ~region
    out[region] = int(np.median(image[surround])) if surround.any() else 0
    return out


def blur(image: np.ndarray, region: np.ndarray, sigma: float = 15.0) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    out = image.copy()
    out[region] = blurred[region]
    return out


def inpaint(image: np.ndarray, region: np.ndarray, radius: int = 15) -> np.ndarray:
    """Fill the region from the surrounding tissue with Telea's method."""
    return cv2.inpaint(image, region.astype(np.uint8), radius, cv2.INPAINT_TELEA)


def keep_only(image: np.ndarray, region: np.ndarray) -> np.ndarray:
    out = np.zeros_like(image)
    out[region] = image[region]
    return out


def random_region(
    lesion: np.ndarray,
    tissue: np.ndarray,
    rng: np.random.Generator,
    attempts: int = 200,
    avoid: np.ndarray | None = None,
) -> np.ndarray:
    """Move the shape of ``lesion`` to a random spot inside the breast.

    The spot must lie at least 95% inside the breast and must not touch the
    lesion widened by 10 pixels, nor ``avoid`` if given. Returns an empty mask
    when no such spot is found.
    """
    if not lesion.any():
        return np.zeros_like(lesion)
    rows, cols = np.nonzero(lesion)
    top, left = rows.min(), cols.min()
    shape = lesion[top : rows.max() + 1, left : cols.max() + 1]
    height, width = lesion.shape
    avoid = dilate(lesion, 10) if avoid is None else dilate(lesion, 10) | avoid
    for _ in range(attempts):
        y = rng.integers(0, height - shape.shape[0] + 1)
        x = rng.integers(0, width - shape.shape[1] + 1)
        candidate = np.zeros_like(lesion)
        candidate[y : y + shape.shape[0], x : x + shape.shape[1]] = shape
        inside = (candidate & tissue).sum() / candidate.sum()
        if inside > 0.95 and not (candidate & avoid).any():
            return candidate
    return np.zeros_like(lesion)


def covering_disc(lesion: np.ndarray, margin: int = 10) -> np.ndarray:
    """The smallest discs that cover each part of the lesion widened by ``margin``.

    One disc is drawn per connected component, so two separate masses do not
    get one large disc over the tissue between them. Removing discs instead of
    the lesion's own outline hides the shape of its margin; the disc's size
    still follows the lesion's size.
    """
    if not lesion.any():
        return np.zeros_like(lesion)
    widened = dilate(lesion, margin)
    count, labels = cv2.connectedComponents(widened.astype(np.uint8))
    disc = np.zeros(lesion.shape, np.uint8)
    for label in range(1, count):
        rows, cols = np.nonzero(labels == label)
        (cx, cy), radius = cv2.minEnclosingCircle(np.stack([cols, rows], axis=1).astype(np.float32))
        cv2.circle(disc, (int(round(cx)), int(round(cy))), int(np.ceil(radius)) + 1, 1, -1)
    return (disc > 0) | widened


def area_matched_outline(lesion: np.ndarray, target_area: int, max_margin: int = 200) -> np.ndarray:
    """The lesion widened until its area first reaches ``target_area``: its own outline, the disc's area."""
    for margin in range(0, max_margin + 1):
        region = dilate(lesion, margin)
        if region.sum() >= target_area:
            return region
    return dilate(lesion, max_margin)


def _ring_mean(image: np.ndarray, region: np.ndarray, tissue: np.ndarray, width: int = 15) -> float:
    ring = dilate(region, width) & ~region & tissue
    return float(image[ring].mean()) if ring.any() else float("nan")


def matched_random_region(
    region: np.ndarray,
    lesion: np.ndarray,
    tissue: np.ndarray,
    image: np.ndarray,
    rng: np.random.Generator,
    attempts: int = 300,
    pool: int = 10,
) -> np.ndarray:
    """Move ``region`` to a random spot in the breast whose surrounding tissue matches the lesion's.

    Candidate spots must lie at least 95% inside the breast and must not touch
    the region or the lesion widened by 10 pixels. Among the valid candidates,
    one is drawn at random from the ``pool`` whose mean intensity in a 15-pixel
    ring is closest to that around the original region, so the control lands in
    tissue of similar density. Returns an empty mask when no spot is found.
    """
    if not region.any():
        return np.zeros_like(region)
    rows, cols = np.nonzero(region)
    top, left = rows.min(), cols.min()
    shape = region[top : rows.max() + 1, left : cols.max() + 1]
    height, width = region.shape
    avoid = dilate(region | lesion, 10)
    target = _ring_mean(image, region, tissue)
    found = []
    for _ in range(attempts):
        y = rng.integers(0, height - shape.shape[0] + 1)
        x = rng.integers(0, width - shape.shape[1] + 1)
        candidate = np.zeros_like(region)
        candidate[y : y + shape.shape[0], x : x + shape.shape[1]] = shape
        if (candidate & tissue).sum() / candidate.sum() > 0.95 and not (candidate & avoid).any():
            found.append((abs(_ring_mean(image, candidate, tissue) - target), candidate))
    if not found:
        return np.zeros_like(region)
    found.sort(key=lambda item: item[0])
    return found[rng.integers(0, min(pool, len(found)))][1]


@dataclass(frozen=True)
class Condition:
    name: str
    apply: Callable[[np.ndarray, np.ndarray, np.ndarray, np.random.Generator], np.ndarray]
    stochastic: bool = False
    params: dict = field(default_factory=dict)


def standard_conditions(margins: tuple[int, ...] = (0, 10, 25)) -> list[Condition]:
    """The full set of conditions used in the experiment.

    Margins are in pixels at the cached resolution.
    """
    conditions = [Condition("full", lambda im, les, tis, rng: im)]
    for m in margins:
        conditions += [
            Condition(f"blackout_m{m}", lambda im, les, tis, rng, m=m: blackout(im, dilate(les, m)), params={"margin": m}),
            Condition(f"meanfill_m{m}", lambda im, les, tis, rng, m=m: mean_fill(im, dilate(les, m), tis), params={"margin": m}),
            Condition(f"blur_m{m}", lambda im, les, tis, rng, m=m: blur(im, dilate(les, m)), params={"margin": m}),
            Condition(f"inpaint_m{m}", lambda im, les, tis, rng, m=m: inpaint(im, dilate(les, m)), params={"margin": m}),
            Condition(
                f"random_blackout_m{m}",
                lambda im, les, tis, rng, m=m: blackout(im, dilate(random_region(les, tis, rng), m)),
                stochastic=True,
                params={"margin": m},
            ),
            Condition(
                f"random_inpaint_m{m}",
                lambda im, les, tis, rng, m=m: inpaint(im, dilate(random_region(les, tis, rng), m)),
                stochastic=True,
                params={"margin": m},
            ),
        ]
    conditions += [
        Condition("lesion_only_m0", lambda im, les, tis, rng: keep_only(im, les), params={"margin": 0}),
        Condition("lesion_only_m25", lambda im, les, tis, rng: keep_only(im, dilate(les, 25)), params={"margin": 25}),
        Condition("breast_only", lambda im, les, tis, rng: keep_only(im, tis)),
    ]
    return conditions


FILLS = {"blackout": blackout, "inpaint": inpaint}


def hotspot_bases(margins: tuple[int, ...] = (0, 25), fills: tuple[str, ...] = ("blackout", "inpaint")) -> list[tuple[str, str, int]]:
    """Occlusion conditions after which the Grad-CAM hotspot is also removed, as (name, fill, margin)."""
    return [(f"{fill}_m{m}", fill, m) for fill in fills for m in margins]


def revision_conditions() -> list[Condition]:
    """Conditions added in revision.

    Disc-shaped occluders that hide the lesion's outline, the lesion's own outline widened to the
    same area, density-matched random controls, and background only. A stochastic control whose
    region could not be placed leaves the image unchanged and is dropped by the experiment, so
    images without a placement are missing from that condition rather than scored as unaltered.
    """
    return [
        Condition("full", lambda im, les, tis, rng: im),
        Condition("disc_blackout", lambda im, les, tis, rng: blackout(im, covering_disc(les))),
        Condition("disc_inpaint", lambda im, les, tis, rng: inpaint(im, covering_disc(les))),
        Condition(
            "areamatched_blackout",
            lambda im, les, tis, rng: blackout(im, area_matched_outline(les, int(covering_disc(les).sum()))),
        ),
        Condition(
            "areamatched_inpaint",
            lambda im, les, tis, rng: inpaint(im, area_matched_outline(les, int(covering_disc(les).sum()))),
        ),
        Condition(
            "matched_disc_blackout",
            lambda im, les, tis, rng: blackout(im, matched_random_region(covering_disc(les), les, tis, im, rng)),
            stochastic=True,
        ),
        Condition(
            "matched_disc_inpaint",
            lambda im, les, tis, rng: inpaint(im, matched_random_region(covering_disc(les), les, tis, im, rng)),
            stochastic=True,
        ),
        Condition(
            "matched_random_inpaint_m0",
            lambda im, les, tis, rng: inpaint(im, matched_random_region(les, les, tis, im, rng)),
            stochastic=True,
        ),
        Condition("background_only", lambda im, les, tis, rng: keep_only(im, ~tis)),
    ]
