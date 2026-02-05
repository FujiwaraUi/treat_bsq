#!/usr/bin/env python3
"""
read_bsq.py

ENVI BSQ (.bsq + .hdr) reader for hyperspectral cubes.

- Default: memory-map the BSQ file to avoid loading ~1.5GB into RAM.
- Supports: ENVI header parsing (scalar + {list}).
- Header used fields: samples, lines, bands, data type, byte order, header offset,
  reflectance scale factor, data ignore value, wavelength, default bands.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


# ENVI data type -> numpy base dtype
# (common subset; extend if needed)
ENVI_DTYPE_MAP = {
    1: np.uint8,
    2: np.int16,
    3: np.int32,
    4: np.float32,
    5: np.float64,
    12: np.uint16,
    13: np.uint32,
    14: np.int64,
    15: np.uint64,
    # 6: np.complex64, 9: np.complex128  # uncomment if you have complex data
}


def _to_number_or_str(s: str) -> Any:
    s = s.strip()
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    if re.fullmatch(r"[+-]?(?:\d*\.\d+|\d+)(?:[eE][+-]?\d+)?", s):
        return float(s)
    return s


def parse_envi_header(hdr_path: str | Path) -> Dict[str, Any]:
    """
    Minimal ENVI header parser that supports:
      key = value
      key = {a, b, c, ...}  (possibly multiline)
    Returns a dict with lowercase keys and normalized spaces (e.g. 'header offset').
    """
    hdr_path = Path(hdr_path)
    text = hdr_path.read_text(errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    if lines and lines[0].upper() == "ENVI":
        lines = lines[1:]

    meta: Dict[str, Any] = {}
    i = 0
    while i < len(lines):
        ln = lines[i]
        if "=" not in ln:
            i += 1
            continue

        key, val = [x.strip() for x in ln.split("=", 1)]

        # collect multiline {...}
        if val.startswith("{") and not val.endswith("}"):
            buf = [val]
            i += 1
            while i < len(lines):
                buf.append(lines[i])
                if lines[i].endswith("}"):
                    break
                i += 1
            val = " ".join(buf)

        key = re.sub(r"\s+", " ", key).lower()
        meta[key] = val.strip()
        i += 1

    # postprocess scalars/lists
    def strip_braces(v: str) -> str:
        v = v.strip()
        if v.startswith("{") and v.endswith("}"):
            return v[1:-1]
        return v

    for k, v in list(meta.items()):
        vv = v.strip()
        if vv.startswith("{") and vv.endswith("}"):
            body = strip_braces(vv)
            items = [it.strip() for it in body.split(",") if it.strip()]
            meta[k] = [_to_number_or_str(it) for it in items]
        else:
            meta[k] = _to_number_or_str(strip_braces(vv))

    return meta


def envi_numpy_dtype(envi_data_type: int, byte_order: int) -> np.dtype:
    """
    byte_order: 0=little endian, 1=big endian
    """
    if envi_data_type not in ENVI_DTYPE_MAP:
        raise ValueError(f"Unsupported ENVI data type: {envi_data_type}")

    base = np.dtype(ENVI_DTYPE_MAP[envi_data_type])
    endian = "<" if int(byte_order) == 0 else ">"
    return base.newbyteorder(endian)


def open_bsq_memmap(
    bsq_path: str | Path,
    meta: Dict[str, Any],
    mode: str = "r",
) -> np.memmap:
    """
    Open BSQ as memmap with shape (bands, lines, samples).
    """
    bsq_path = Path(bsq_path)

    samples = int(meta["samples"])
    lines = int(meta["lines"])
    bands = int(meta["bands"])
    offset = int(meta.get("header offset", 0))
    dtype = envi_numpy_dtype(int(meta["data type"]), int(meta.get("byte order", 0)))

    # Sanity check (best-effort)
    expected = offset + (samples * lines * bands * dtype.itemsize)
    actual = bsq_path.stat().st_size
    if actual < expected:
        raise ValueError(
            f"File too small: actual={actual} bytes, expected>={expected} bytes. "
            f"Check header fields (samples/lines/bands/data type/offset)."
        )

    mm = np.memmap(
        bsq_path,
        dtype=dtype,
        mode=mode,
        offset=offset,
        shape=(bands, lines, samples),
        order="C",
    )
    return mm


def read_bsq(
    bsq_path: str | Path,
    hdr_path: str | Path,
    *,
    mmap: bool = True,
    output_order: str = "bls",
    scale_reflectance: bool = True,
    mask_ignore_value: bool = True,
    as_float32: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Read BSQ cube.

    Returns:
      cube, meta
    cube:
      - output_order="bls": (bands, lines, samples)
      - output_order="lsb": (lines, samples, bands)  (a view when mmap=True)
    """
    meta = parse_envi_header(hdr_path)

    interleave = str(meta.get("interleave", "")).strip().upper()
    if interleave != "BSQ":
        raise ValueError(f"interleave is {interleave}, but this reader is for BSQ only.")

    if mmap:
        cube = open_bsq_memmap(bsq_path, meta, mode="r")
    else:
        # load whole file
        samples = int(meta["samples"])
        lines = int(meta["lines"])
        bands = int(meta["bands"])
        offset = int(meta.get("header offset", 0))
        dtype = envi_numpy_dtype(int(meta["data type"]), int(meta.get("byte order", 0)))

        with open(bsq_path, "rb") as f:
            f.seek(offset)
            arr = np.fromfile(f, dtype=dtype, count=samples * lines * bands)
        cube = arr.reshape((bands, lines, samples))

    # Optional scaling/masking (forces a float copy if enabled)
    if scale_reflectance or mask_ignore_value or as_float32:
        cube_f = cube.astype(np.float32, copy=True) if as_float32 else cube.astype(np.float64, copy=True)

        if mask_ignore_value and "data ignore value" in meta:
            ign = float(meta["data ignore value"])
            cube_f[cube_f == ign] = np.nan

        if scale_reflectance and "reflectance scale factor" in meta:
            sf = float(meta["reflectance scale factor"])
            if sf != 0:
                cube_f /= sf

        cube = cube_f

    if output_order.lower() == "bls":
        return cube, meta
    if output_order.lower() == "lsb":
        return np.moveaxis(cube, 0, -1), meta

    raise ValueError("output_order must be 'bls' or 'lsb'.")


def _cli() -> None:
    p = argparse.ArgumentParser(description="Read ENVI BSQ with its header.")
    p.add_argument("--bsq", required=True, help="Path to .bsq file")
    p.add_argument("--hdr", required=True, help="Path to .hdr file")
    p.add_argument("--no-mmap", action="store_true", help="Load entire cube into RAM (not recommended)")
    p.add_argument("--order", default="bls", choices=["bls", "lsb"], help="Return array order")
    p.add_argument("--no-scale", action="store_true", help="Do not apply reflectance scale factor")
    p.add_argument("--no-mask", action="store_true", help="Do not mask data ignore value")
    p.add_argument("--band", type=int, default=None, help="1-based band index to print quick stats for")
    args = p.parse_args()

    cube, meta = read_bsq(
        args.bsq,
        args.hdr,
        mmap=not args.no_mmap,
        output_order=args.order,
        scale_reflectance=not args.no_scale,
        mask_ignore_value=not args.no_mask,
        as_float32=True,
    )

    print("=== META (subset) ===")
    for k in ["samples", "lines", "bands", "data type", "byte order", "interleave", "header offset",
              "reflectance scale factor", "data ignore value"]:
        if k in meta:
            print(f"{k}: {meta[k]}")

    print("=== CUBE ===")
    print("shape:", cube.shape)
    print("dtype:", cube.dtype)

    if args.band is not None:
        b = args.band - 1
        if args.order == "bls":
            img = cube[b]
        else:
            img = cube[:, :, b]
        finite = np.isfinite(img)
        if finite.any():
            print(f"=== BAND {args.band} stats (finite only) ===")
            print("min:", float(np.nanmin(img)))
            print("max:", float(np.nanmax(img)))
            print("mean:", float(np.nanmean(img)))
        else:
            print(f"Band {args.band}: all values are NaN/inf after masking.")


if __name__ == "__main__":
    _cli()
