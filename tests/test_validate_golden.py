"""Golden-frame regression for the deterministic generators (cards, badges, logo, boot frame,
thumbnail gradient). Tolerance-based (SSIM + histogram): never byte equality, never encoded video.
Regenerate with UPDATE_GOLDEN=1 after an intended visual change."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import uniform_filter

from src import theme, thumbs

GOLDEN = Path(__file__).parent / "golden"


def ssim(a: np.ndarray, b: np.ndarray, win: int = 7) -> float:
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = uniform_filter(a, win), uniform_filter(b, win)
    va, vb = uniform_filter(a * a, win) - mu_a ** 2, uniform_filter(b * b, win) - mu_b ** 2
    cov = uniform_filter(a * b, win) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return float(s.mean())


def hist_similarity(a: Image.Image, b: Image.Image) -> float:
    ha = np.histogram(np.asarray(a.convert("L")), 32, (0, 256))[0].astype(float)
    hb = np.histogram(np.asarray(b.convert("L")), 32, (0, 256))[0].astype(float)
    return float(np.minimum(ha / ha.sum(), hb / hb.sum()).sum())


def flat(im: Image.Image) -> Image.Image:
    """Composite RGBA over mid-gray so transparent areas compare fairly."""
    bg = Image.new("RGBA", im.size, (60, 60, 60, 255))
    bg.alpha_composite(im.convert("RGBA"))
    return bg.convert("RGB")


def check_golden(name: str, im: Image.Image, min_ssim: float = 0.97) -> None:
    im = flat(im)
    path = GOLDEN / f"{name}.png"
    if os.environ.get("UPDATE_GOLDEN") or not path.is_file():
        GOLDEN.mkdir(exist_ok=True)
        im.save(path)
        if not os.environ.get("UPDATE_GOLDEN"):
            pytest.skip(f"golden {name} created; commit it")
    ref = Image.open(path).convert("RGB")
    assert ref.size == im.size, f"{name}: size {im.size} != golden {ref.size}"
    s = ssim(np.asarray(ref.convert("L")), np.asarray(im.convert("L")))
    assert s >= min_ssim, f"{name}: SSIM {s:.4f} < {min_ssim}"
    assert hist_similarity(ref, im) >= 0.95


def test_ssim_detects_changes() -> None:
    a = Image.new("L", (80, 80), 100)
    b = a.copy()
    b.paste(255, (10, 10, 60, 60))
    arr = np.asarray(a)
    assert ssim(arr, arr) > 0.999 and ssim(arr, np.asarray(b)) < 0.9


def test_golden_terminal_badge() -> None:
    check_golden("badge_terminal", theme.terminal_badge("Spherical aberration", "normal"))


def test_golden_terminal_lower_third() -> None:
    check_golden("lower_third_terminal", theme.terminal_lower_third("Mirror test", "technical"))


def test_golden_logo() -> None:
    check_golden("logo", theme.logo_image(14, word="TEST"))


def test_golden_grid_background() -> None:
    check_golden("grid_bg", theme.grid_background(320, 180))


def test_golden_boot_frame() -> None:
    check_golden("boot_intro", theme.boot_frame("intro", 1.2, 320, 180, duration=3.0))


def test_golden_thumb_gradient() -> None:
    base = Image.new("RGBA", (320, 180), (30, 60, 120, 255))
    base.alpha_composite(thumbs.gradient(320, 180, "bottom", 220))
    check_golden("thumb_gradient", base, 0.99)


def test_golden_mismatch_is_caught() -> None:
    ref = Image.open(GOLDEN / "badge_terminal.png") if (GOLDEN / "badge_terminal.png").is_file() else None
    if ref is None:
        pytest.skip("golden not generated yet")
    other = theme.terminal_badge("Completely different words here", "normal")
    other = flat(other).resize(ref.size)
    assert ssim(np.asarray(ref.convert("L")), np.asarray(other.convert("L"))) < 0.97
