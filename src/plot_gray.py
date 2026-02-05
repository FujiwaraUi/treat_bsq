#!/usr/bin/env python3
"""
plot_gray.py

Load ENVI BSQ and export a single band image as grayscale PNG.

- Uses memmap via read_bsq.open_bsq_memmap to avoid reading the whole cube.
- Masks ignore value (if present) and applies reflectance scale factor (if present).
- Contrast stretch: percentile [pmin, pmax] ignoring NaNs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from read_bsq import parse_envi_header, open_bsq_memmap


def normalize_percentile(img: np.ndarray, pmin: float, pmax: float) -> np.ndarray:
    """
    Normalize to [0,1] using percentile stretch, ignoring NaNs.
    """
    finite = np.isfinite(img)
    if not finite.any():
        return np.zeros_like(img, dtype=np.float32)

    lo = np.nanpercentile(img, pmin)
    hi = np.nanpercentile(img, pmax)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        # fallback: min-max
        lo = np.nanmin(img)
        hi = np.nanmax(img)
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return np.zeros_like(img, dtype=np.float32)

    out = (img - lo) / (hi - lo)
    out = np.clip(out, 0.0, 1.0)
    out[~finite] = 0.0  # put NaNs to black
    return out.astype(np.float32)


def pick_default_band(meta: dict) -> int:
    """
    Choose a reasonable default band (1-based):
    - If 'default bands' exists, use its first element.
    - Else use middle band.
    """
    if "default bands" in meta and isinstance(meta["default bands"], list) and len(meta["default bands"]) > 0:
        b = int(meta["default bands"][0])
        if b >= 1:
            return b
    return int(meta["bands"]) // 2 + 1


def main() -> None:
    p = argparse.ArgumentParser(description="Export a single ENVI BSQ band as grayscale PNG.")
    p.add_argument("--bsq", required=True, help="Path to .bsq file")
    p.add_argument("--hdr", required=True, help="Path to .hdr file")
    p.add_argument("--band", type=int, default=None, help="1-based band index (default: hdr default bands[0])")
    p.add_argument("--out", default=None, help="Output PNG path (default: gray_band###.png)")
    p.add_argument("--pmin", type=float, default=2.0, help="Lower percentile for contrast stretch")
    p.add_argument("--pmax", type=float, default=98.0, help="Upper percentile for contrast stretch")
    p.add_argument("--no-scale", action="store_true", help="Do not apply reflectance scale factor")
    p.add_argument("--no-mask", action="store_true", help="Do not mask data ignore value")
    args = p.parse_args()

    meta = parse_envi_header(args.hdr)

    interleave = str(meta.get("interleave", "")).strip().upper()
    if interleave != "BSQ":
        raise SystemExit(f"interleave is {interleave}, but this script expects BSQ.")

    band = args.band if args.band is not None else pick_default_band(meta)
    bands = int(meta["bands"])
    if not (1 <= band <= bands):
        raise SystemExit(f"--band must be in [1, {bands}] but got {band}")

    out_path = Path(args.out) if args.out else Path(f"gray_band{band:03d}.png")

    mm = open_bsq_memmap(args.bsq, meta, mode="r")
    raw = mm[band - 1].astype(np.float32, copy=True)  # (lines, samples)

    if (not args.no_mask) and ("data ignore value" in meta):
        ign = float(meta["data ignore value"])
        raw[raw == ign] = np.nan

    if (not args.no_scale) and ("reflectance scale factor" in meta):
        sf = float(meta["reflectance scale factor"])
        if sf != 0:
            raw /= sf

    img01 = normalize_percentile(raw, args.pmin, args.pmax)

    # save grayscale PNG
    plt.imsave(out_path.as_posix(), img01, cmap="gray", vmin=0.0, vmax=1.0)

    wl = None
    if "wavelength" in meta and isinstance(meta["wavelength"], list) and len(meta["wavelength"]) >= band:
        wl = meta["wavelength"][band - 1]

    print(f"Saved: {out_path}")
    print(f"Band: {band}/{bands}" + (f", wavelength={wl}" if wl is not None else ""))
    print(f"Image shape (lines, samples): {img01.shape}")


if __name__ == "__main__":
    main()
