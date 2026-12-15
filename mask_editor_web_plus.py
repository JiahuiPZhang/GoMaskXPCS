#!/usr/bin/env python3
"""XPCS Manual Mask Editor Plus (Cross-Platform Web GUI).

Single-file, ultra-lightweight web GUI using only Python stdlib (`http.server`,
`webbrowser`) + `numpy` + `matplotlib` (optional `h5py` for `.hdf` export and
optional `astropy` for FITS; includes built-in pure-NumPy SPE 2.x/3.0 and FITS
readers). Runs identically on Windows, macOS, and Linux, and over SSH forwarding.

Plus Features:
  - Draw stackable Rectangle (R), Circle (C), and Polygon (P) masks in +Mask / -Erase mode
  - Full Select / Move / Resize (V):
      * Drag any Circle, Rectangle, or Polygon to translate it smoothly
      * Drag Circle circumference handles to resize radius, Rectangle 8 handles
        to resize edges/corners, or Polygon vertices to reshape
      * Fine-tune with Arrow keys (1 px, Shift+Arrow = 10 px), +/- to scale,
        Delete to remove, Ctrl+D to duplicate, or type exact coordinates in sidebar
      * Sidebar Shape List to pick, toggle +Mask/-Erase, or delete any shape
  - Full snapshot Undo (Ctrl+Z) / Redo (Ctrl+Y) covering draw, move, resize, delete
  - Smooth wheel zoom, right-drag / Space+drag pan, live (x, y, I) readout
  - Robust export: saves `<prefix>.npy` + `<prefix>.jpg`, and `<prefix>.hdf`
    whenever `h5py` is available (gracefully skips `.hdf` if `h5py` is missing).
"""

from __future__ import annotations

import argparse
import base64
import copy
import io
import json
from pathlib import Path
import struct
import threading
from urllib.parse import parse_qs, urlparse
import webbrowser
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.path import Path as MplPath
import numpy as np


# ==============================================================================
# 1. Pure-NumPy SPE 2.x/3.0, FITS, NPY & Mask Readers
# ==============================================================================

_SPE2_DTYPES = {
    0: np.float32, 1: np.int32, 2: np.int16, 3: np.uint16,
    5: np.float64, 6: np.uint8, 8: np.uint32,
}
_SPE3_PIXEL_FORMATS = {
    "MonochromeUnsigned16": np.uint16, "MonochromeUnsigned32": np.uint32,
    "MonochromeFloating32": np.float32, "MonochromeSigned16": np.int16,
    "MonochromeSigned32": np.int32, "MonochromeUnsigned8": np.uint8,
}
_FITS_DTYPES = {
    8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8",
}


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _read_spe_bytes(raw_bytes: bytes) -> np.ndarray:
    buf = io.BytesIO(raw_bytes)
    header = buf.read(4100)
    if len(header) < 4100:
        raise ValueError("File too short to be a valid SPE file.")

    xdim = struct.unpack_from("<H", header, 42)[0]
    ydim = struct.unpack_from("<H", header, 656)[0]
    datatype_code = struct.unpack_from("<h", header, 108)[0]
    num_frames = struct.unpack_from("<i", header, 1446)[0]
    xml_offset = struct.unpack_from("<Q", header, 678)[0]
    file_ver = struct.unpack_from("<f", header, 1992)[0]

    if file_ver >= 3.0 and xml_offset >= 4100:
        try:
            root = ET.fromstring(raw_bytes[xml_offset:].decode("utf-8", errors="ignore"))
            frame_block = None
            for elem in root.iter():
                if _strip_ns(elem.tag) == "DataBlock" and elem.attrib.get("type") == "Frame":
                    frame_block = elem
                    break
            if frame_block is not None:
                count = int(frame_block.attrib.get("count", max(num_frames, 1)))
                frame_stride = int(frame_block.attrib.get("stride", 0))
                pfmt = frame_block.attrib.get("pixelFormat", "")
                dtype = _SPE3_PIXEL_FORMATS.get(pfmt, _SPE2_DTYPES.get(datatype_code, np.uint16))
                width, height = xdim, ydim
                for child in frame_block:
                    if _strip_ns(child.tag) == "DataBlock" and child.attrib.get("type") == "Region":
                        width = int(child.attrib.get("width", width))
                        height = int(child.attrib.get("height", height))
                        break
                img_bytes = height * width * np.dtype(dtype).itemsize
                if frame_stride < img_bytes:
                    frame_stride = img_bytes
                frames = np.empty((count, height, width), dtype=dtype)
                for i in range(count):
                    off = 4100 + i * frame_stride
                    frames[i] = np.frombuffer(
                        raw_bytes[off:off + img_bytes], dtype=dtype, count=height * width
                    ).reshape(height, width)
                return frames
        except Exception:
            pass

    dtype = _SPE2_DTYPES.get(datatype_code)
    if dtype is None:
        raise ValueError(f"Unsupported SPE datatype code: {datatype_code}")
    count = max(int(num_frames), 1)
    n_el = count * ydim * xdim
    arr = np.frombuffer(raw_bytes[4100:4100 + n_el * np.dtype(dtype).itemsize], dtype=dtype, count=n_el)
    return arr.reshape(count, ydim, xdim)


def _read_fits_pure_numpy(raw_bytes: bytes) -> np.ndarray:
    """Zero-dependency pure-NumPy FITS reader (handles 2D/3D primary or extension HDUs)."""
    pos = 0
    total = len(raw_bytes)
    while pos + 2880 <= total:
        cards: dict[str, str] = {}
        found_end = False
        while pos + 2880 <= total:
            block = raw_bytes[pos:pos + 2880]
            pos += 2880
            for i in range(0, 2880, 80):
                card = block[i:i + 80].decode("ascii", errors="ignore")
                key = card[:8].strip()
                if key == "END":
                    found_end = True
                    break
                if "=" in card[8:10]:
                    cards[key] = card[10:].split("/", 1)[0].strip()
            if found_end:
                break
        if not found_end:
            break

        bitpix = int(cards.get("BITPIX", "0"))
        naxis = int(cards.get("NAXIS", "0"))
        dims = [int(cards.get(f"NAXIS{k}", "0")) for k in range(1, naxis + 1)]
        pcount = int(cards.get("PCOUNT", "0"))
        gcount = int(cards.get("GCOUNT", "1"))
        bzero = float(cards.get("BZERO", "0.0"))
        bscale = float(cards.get("BSCALE", "1.0"))

        n_elem = 1
        for d in dims:
            n_elem *= d
        data_bytes = (abs(bitpix) // 8) * gcount * (pcount + (n_elem if naxis > 0 else 0))
        padded_bytes = ((data_bytes + 2879) // 2880) * 2880

        if naxis >= 2 and bitpix in _FITS_DTYPES and n_elem > 0 and pos + data_bytes <= total:
            dt = np.dtype(_FITS_DTYPES[bitpix])
            arr = np.frombuffer(raw_bytes[pos:pos + n_elem * dt.itemsize], dtype=dt, count=n_elem)
            arr = arr.reshape(tuple(reversed(dims))).astype(np.float64)
            if bscale != 1.0 or bzero != 0.0:
                arr = arr * bscale + bzero
            arr = np.squeeze(arr)
            if arr.ndim == 3:
                return arr.mean(axis=0)
            if arr.ndim == 2:
                return arr

        pos += padded_bytes
    raise ValueError("Could not locate a 2D/3D image HDU inside the FITS file.")


def _read_fits_bytes(raw_bytes: bytes) -> np.ndarray:
    try:
        from astropy.io import fits
        with fits.open(io.BytesIO(raw_bytes), memmap=False) as hdus:
            for hdu in hdus:
                if hdu.data is not None and np.ndim(hdu.data) >= 2:
                    arr = np.squeeze(np.asarray(hdu.data, dtype=np.float64))
                    if arr.ndim == 3:
                        return arr.mean(axis=0)
                    if arr.ndim == 2:
                        return arr
    except ImportError:
        pass
    return _read_fits_pure_numpy(raw_bytes)


def load_image_from_bytes(filename: str, raw_bytes: bytes, threshold: float = 6.5e4) -> np.ndarray:
    ext = Path(filename).suffix.lower()
    if ext == ".spe":
        frames = _read_spe_bytes(raw_bytes)
        img = frames[0].astype(np.float64) if frames.shape[0] == 1 else frames.astype(np.float64).mean(axis=0)
    elif ext in (".fits", ".fit", ".fts"):
        img = _read_fits_bytes(raw_bytes)
    elif ext == ".npy":
        arr = np.squeeze(np.load(io.BytesIO(raw_bytes)))
        img = arr.mean(axis=0).astype(np.float64) if arr.ndim == 3 else arr.astype(np.float64)
    else:
        arr = plt.imread(io.BytesIO(raw_bytes), format=ext.lstrip(".") or None)
        img = arr.mean(axis=2).astype(np.float64) if arr.ndim == 3 else arr.astype(np.float64)

    img = np.squeeze(img)
    if img.ndim != 2:
        raise ValueError(f"Expected 2D detector image, got shape {img.shape}.")
    img[~np.isfinite(img)] = 0.0
    if threshold > 0:
        img[img > threshold] = 0.0
    return np.ascontiguousarray(img)


def load_mask_from_bytes(filename: str, raw_bytes: bytes, target_shape: tuple[int, int]) -> np.ndarray:
    ext = Path(filename).suffix.lower()
    H, W = target_shape
    if ext == ".npy":
        raw = np.load(io.BytesIO(raw_bytes)).astype(bool)
    elif ext in (".hdf", ".h5"):
        try:
            import h5py
        except ImportError as exc:
            raise ValueError("Loading .hdf/.h5 requires h5py. Install h5py or load a .npy mask instead.") from exc
        with h5py.File(io.BytesIO(raw_bytes), "r") as f:
            raw = None
            for key in ("M_ROIMask", "mask", "data", "entry/mask"):
                if key in f:
                    raw = np.array(f[key], dtype=bool)
                    break
            if raw is None:
                raw = np.array(f[list(f.keys())[0]], dtype=bool)
    else:
        raise ValueError(f"Unsupported mask file format: {ext}")

    if raw.shape == (H, W):
        return np.ascontiguousarray(raw.copy())
    if raw.T.shape == (H, W):
        return np.ascontiguousarray(raw.T.copy())
    raise ValueError(f"Mask shape {raw.shape} does not match image shape {(H, W)}.")


# ==============================================================================
# 2. Vector-Shape Mask Rasterizer, PNG Renderer & Export Bundle
# ==============================================================================

def rasterize_mask(shape: tuple[int, int], base_mask: np.ndarray | None, ops: list[dict]) -> np.ndarray:
    """Rasterize ordered rect/circle/polygon add/erase shapes onto boolean (H, W) mask."""
    H, W = shape
    mask = base_mask.copy() if base_mask is not None else np.zeros((H, W), dtype=bool)
    if not ops:
        return mask

    Y, X = np.indices((H, W), dtype=np.float64)
    for op in ops:
        kind = op.get("type")
        val = op.get("mode", "add") != "erase"
        if kind == "clear":
            mask[:, :] = False
        elif kind == "rect":
            x0, x1 = sorted([float(op["x0"]), float(op["x1"])])
            y0, y1 = sorted([float(op["y0"]), float(op["y1"])])
            ix0, ix1 = max(0, int(np.floor(x0))), min(W, int(np.ceil(x1)) + 1)
            iy0, iy1 = max(0, int(np.floor(y0))), min(H, int(np.ceil(y1)) + 1)
            if ix1 > ix0 and iy1 > iy0:
                mask[iy0:iy1, ix0:ix1] = val
        elif kind == "circle":
            cx, cy, r = float(op["cx"]), float(op["cy"]), max(0.0, float(op["r"]))
            ix0, ix1 = max(0, int(np.floor(cx - r))), min(W, int(np.ceil(cx + r)) + 1)
            iy0, iy1 = max(0, int(np.floor(cy - r))), min(H, int(np.ceil(cy + r)) + 1)
            if ix1 > ix0 and iy1 > iy0:
                sub = ((X[iy0:iy1, ix0:ix1] - cx) ** 2 + (Y[iy0:iy1, ix0:ix1] - cy) ** 2) <= (r * r)
                mask[iy0:iy1, ix0:ix1][sub] = val
        elif kind == "poly":
            pts = op.get("points", [])
            if len(pts) >= 3:
                arr = np.asarray(pts, dtype=np.float64)
                ix0, ix1 = max(0, int(np.floor(arr[:, 0].min()))), min(W, int(np.ceil(arr[:, 0].max())) + 1)
                iy0, iy1 = max(0, int(np.floor(arr[:, 1].min()))), min(H, int(np.ceil(arr[:, 1].max())) + 1)
                if ix1 > ix0 and iy1 > iy0:
                    grid_pts = np.column_stack([X[iy0:iy1, ix0:ix1].ravel(), Y[iy0:iy1, ix0:ix1].ravel()])
                    inside = MplPath(arr).contains_points(grid_pts).reshape(iy1 - iy0, ix1 - ix0)
                    mask[iy0:iy1, ix0:ix1][inside] = val
    return mask


def render_display_png_b64(img: np.ndarray, scale: str = "ln", cmap_name: str = "rainbow",
                           p_low: float = 1.0, p_high: float = 99.5) -> str:
    """Render 2D detector image (origin='lower' -> vertically flipped) as base64 PNG."""
    disp = np.log1p(np.maximum(img, 0.0)) if scale == "ln" else img.astype(np.float64)
    p_lo, p_hi = (p_low, p_high) if p_low < p_high else (min(p_low, p_high), min(100.0, max(p_low, p_high) + 0.5))
    vmin, vmax = np.percentile(disp, [p_lo, p_hi])
    if vmax <= vmin:
        vmax = vmin + 1.0
    norm = np.clip((disp - vmin) / (vmax - vmin), 0.0, 1.0)
    cmap = plt.get_cmap(cmap_name)
    rgba = (cmap(norm) * 255).astype(np.uint8)
    # C-contiguous flipud required by Pillow >= 10 Image.frombuffer
    rgba = np.ascontiguousarray(np.flipud(rgba))

    buf = io.BytesIO()
    plt.imsave(buf, rgba, format="png")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def save_export_bundle(
    img: np.ndarray,
    mask: np.ndarray,
    ops: list[dict],
    out_dir: Path,
    prefix: str,
    scale: str = "ln",
    cmap_name: str = "rainbow",
    p_low: float = 1.0,
    p_high: float = 99.5,
    transpose_hdf: bool = False,
) -> dict:
    """Save <prefix>.npy, <prefix>.jpg, and (if h5py is installed) <prefix>.hdf."""
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_prefix = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in prefix.strip()) or "custom_mask"

    npy_path = out_dir / f"{safe_prefix}.npy"
    hdf_path = out_dir / f"{safe_prefix}.hdf"
    jpg_path = out_dir / f"{safe_prefix}.jpg"

    # 1. Save .npy (boolean, True = masked/bad, shape = (H, W))
    np.save(npy_path, mask.astype(bool))

    # 2. Save .hdf if h5py is available; gracefully skip otherwise
    hdf_saved = False
    hdf_note = ""
    try:
        import h5py
        hdf_arr = mask.T.astype(np.uint8) if transpose_hdf else mask.astype(np.uint8)
        with h5py.File(hdf_path, "w") as f:
            ds = f.create_dataset("M_ROIMask", data=hdf_arr, compression="gzip")
            ds.attrs["convention"] = "1=masked_bad, 0=valid"
            ds.attrs["transposed"] = bool(transpose_hdf)
            ds.attrs["original_shape_hw"] = list(mask.shape)
            f.attrs["ops_json"] = json.dumps(ops)
        hdf_saved = True
    except ImportError:
        hdf_note = "h5py not installed — skipped .hdf (saved .npy + .jpg)"
    except Exception as exc:
        hdf_note = f".hdf skipped ({exc})"

    # 3. Save .jpg preview (origin='lower', masked pixels painted gray)
    disp = np.log1p(np.maximum(img, 0.0)) if scale == "ln" else img.astype(np.float64)
    p_lo, p_hi = (p_low, p_high) if p_low < p_high else (min(p_low, p_high), min(100.0, max(p_low, p_high) + 0.5))
    valid_vals = disp[~mask]
    if valid_vals.size > 0:
        vmin, vmax = np.percentile(valid_vals, [p_lo, p_hi])
    else:
        vmin, vmax = np.percentile(disp, [p_lo, p_hi])
    if vmax <= vmin:
        vmax = vmin + 1.0

    cmap = copy.copy(plt.get_cmap(cmap_name))
    cmap.set_bad("#9ca3af")
    masked_disp = np.ma.masked_where(mask, disp)

    fig, ax = plt.subplots(figsize=(7.6, 6.6), constrained_layout=True, facecolor="white")
    im = ax.imshow(masked_disp, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower", interpolation="nearest")
    ax.set_xlabel("Detector X (px)")
    ax.set_ylabel("Detector Y (px)")
    ax.set_title(
        f"{safe_prefix} | Masked: {100.0 * mask.mean():.2f}% ({int(mask.sum())} px)",
        fontsize=11.5, fontweight="semibold",
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03,
                 label="ln(I + 1)" if scale == "ln" else "Intensity")
    fig.savefig(jpg_path, dpi=200, bbox_inches="tight", format="jpeg", pil_kwargs={"quality": 93})
    plt.close(fig)

    return {
        "npy_path": str(npy_path.resolve()),
        "hdf_path": str(hdf_path.resolve()) if hdf_saved else "",
        "jpg_path": str(jpg_path.resolve()),
        "npy_name": npy_path.name,
        "hdf_name": hdf_path.name if hdf_saved else "",
        "jpg_name": jpg_path.name,
        "hdf_saved": hdf_saved,
        "hdf_note": hdf_note,
        "masked_pixels": int(mask.sum()),
        "masked_pct": round(100.0 * float(mask.mean()), 3),
    }


# ==============================================================================
# 3. Shared App State & Robust HTTP/1.1 Server
# ==============================================================================

class MaskAppState:
    def __init__(self, out_dir: Path, threshold: float):
        self.lock = threading.Lock()
        self.out_dir = out_dir
        self.threshold = threshold
        self.image_name: str = ""
        self.img: np.ndarray | None = None
        self.base_mask: np.ndarray | None = None
        self.base_mask_name: str = ""

    def load_initial(self, img_path: Path | None, mask_path: Path | None):
        if img_path is not None and img_path.is_file():
            self.img = load_image_from_bytes(img_path.name, img_path.read_bytes(), self.threshold)
            self.image_name = img_path.name
            if mask_path is not None and mask_path.is_file():
                self.base_mask = load_mask_from_bytes(mask_path.name, mask_path.read_bytes(), self.img.shape)
                self.base_mask_name = mask_path.name


def make_handler(state: MaskAppState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send_bytes(self, data: bytes, content_type: str, code: int = 200, extra_headers: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, obj: dict, code: int = 200):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(data, "application/json; charset=utf-8", code=code)

        def _read_exact(self, n: int) -> bytes:
            buf = bytearray()
            while len(buf) < n:
                chunk = self.rfile.read(min(n - len(buf), 1024 * 1024))
                if not chunk:
                    break
                buf.extend(chunk)
            return bytes(buf)

        def _read_body(self) -> bytes:
            if (self.headers.get("Expect") or "").lower() == "100-continue":
                self.send_response_only(100)
                self.end_headers()
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                chunks = []
                while True:
                    line = self.rfile.readline().strip()
                    if not line:
                        break
                    size = int(line.split(b";", 1)[0], 16)
                    if size == 0:
                        self.rfile.readline()
                        break
                    chunks.append(self._read_exact(size))
                    self.rfile.readline()
                return b"".join(chunks)
            length = int(self.headers.get("Content-Length", "0"))
            return self._read_exact(length) if length > 0 else b""

        def _read_json(self) -> dict:
            raw = self._read_body()
            return json.loads(raw.decode("utf-8")) if raw else {}

        def _read_upload(self, parsed) -> tuple[str, bytes]:
            ctype = (self.headers.get("Content-Type") or "").lower()
            raw_body = self._read_body()
            if "application/json" in ctype:
                body = json.loads(raw_body.decode("utf-8"))
                return body["filename"], base64.b64decode(body["data_b64"])
            qs = parse_qs(parsed.query)
            fname = qs.get("filename", ["upload.bin"])[0]
            return fname, raw_body

        def do_GET(self):
            parsed = urlparse(self.path)
            try:
                if parsed.path in ("/", "/index.html"):
                    self._send_bytes(HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                    return

                if parsed.path == "/api/local_files":
                    base_dir = state.out_dir
                    img_exts = {".spe", ".fits", ".fit", ".fts", ".npy", ".tif", ".tiff", ".png", ".jpg"}
                    mask_exts = {".hdf", ".h5", ".npy"}
                    imgs = sorted(f.name for f in base_dir.iterdir() if f.is_file() and f.suffix.lower() in img_exts)
                    masks = sorted(f.name for f in base_dir.iterdir() if f.is_file() and f.suffix.lower() in mask_exts)
                    self._send_json({"cwd": str(base_dir.resolve()), "images": imgs, "masks": masks})
                    return

                if parsed.path == "/api/state":
                    qs = parse_qs(parsed.query)
                    scale = qs.get("scale", ["ln"])[0]
                    cmap = qs.get("cmap", ["rainbow"])[0]
                    p_low = float(qs.get("p_low", ["1.0"])[0])
                    p_high = float(qs.get("p_high", ["99.5"])[0])
                    with state.lock:
                        if state.img is None:
                            self._send_json({"loaded": False, "out_dir": str(state.out_dir.resolve())})
                            return
                        H, W = state.img.shape
                        png_b64 = render_display_png_b64(state.img, scale, cmap, p_low, p_high)
                        base_b64 = None
                        if state.base_mask is not None:
                            m_rgba = np.zeros((H, W, 4), dtype=np.uint8)
                            m_flip = np.flipud(state.base_mask)
                            m_rgba[m_flip] = [156, 163, 175, 255]
                            buf = io.BytesIO()
                            plt.imsave(buf, np.ascontiguousarray(m_rgba), format="png")
                            base_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                        self._send_json({
                            "loaded": True,
                            "image_name": state.image_name,
                            "width": W,
                            "height": H,
                            "png_b64": png_b64,
                            "base_mask_name": state.base_mask_name,
                            "base_mask_b64": base_b64,
                            "out_dir": str(state.out_dir.resolve()),
                            "default_prefix": f"{Path(state.image_name).stem}_mask",
                        })
                    return

                if parsed.path == "/api/pixel":
                    qs = parse_qs(parsed.query)
                    x = int(float(qs.get("x", ["0"])[0]))
                    y = int(float(qs.get("y", ["0"])[0]))
                    with state.lock:
                        if state.img is None:
                            self._send_json({"ok": False})
                            return
                        H, W = state.img.shape
                        if 0 <= x < W and 0 <= y < H:
                            self._send_json({"ok": True, "x": x, "y": y, "val": round(float(state.img[y, x]), 2)})
                        else:
                            self._send_json({"ok": False})
                    return

                if parsed.path == "/api/download":
                    qs = parse_qs(parsed.query)
                    fname = Path(qs.get("file", [""])[0]).name
                    fpath = state.out_dir / fname
                    if not fname or not fpath.is_file():
                        self._send_json({"ok": False, "error": "File not found"}, code=404)
                        return
                    raw = fpath.read_bytes()
                    self._send_bytes(
                        raw, "application/octet-stream",
                        extra_headers={"Content-Disposition": f'attachment; filename="{fname}"'},
                    )
                    return

                self._send_json({"ok": False, "error": "Not found"}, code=404)
            except Exception as exc:
                print(f"[ERROR GET] {parsed.path}: {exc}", flush=True)
                self._send_json({"ok": False, "error": str(exc)}, code=500)

        def do_POST(self):
            parsed = urlparse(self.path)
            try:
                if parsed.path == "/api/upload_image":
                    fname, raw = self._read_upload(parsed)
                    img = load_image_from_bytes(fname, raw, state.threshold)
                    with state.lock:
                        state.img = img
                        state.image_name = fname
                        state.base_mask = None
                        state.base_mask_name = ""
                    print(f"[Loaded Image] {fname} shape={img.shape} range=[{img.min():.1f}, {img.max():.1f}]", flush=True)
                    self._send_json({"ok": True, "width": img.shape[1], "height": img.shape[0]})
                    return

                if parsed.path == "/api/upload_mask":
                    fname, raw = self._read_upload(parsed)
                    with state.lock:
                        if state.img is None:
                            raise ValueError("Load a detector image first before loading a mask.")
                        state.base_mask = load_mask_from_bytes(fname, raw, state.img.shape)
                        state.base_mask_name = fname
                    print(f"[Loaded Mask] {fname}", flush=True)
                    self._send_json({"ok": True, "mask_name": fname})
                    return

                body = self._read_json()

                if parsed.path == "/api/load_local":
                    kind = body.get("kind", "image")
                    raw_path = str(body.get("path", "")).strip()
                    fpath = Path(raw_path)
                    if not fpath.is_absolute():
                        fpath = state.out_dir / fpath
                    if not fpath.is_file():
                        raise FileNotFoundError(f"File not found: {fpath}")
                    raw = fpath.read_bytes()
                    if kind == "mask":
                        with state.lock:
                            if state.img is None:
                                raise ValueError("Load a detector image first before loading a mask.")
                            state.base_mask = load_mask_from_bytes(fpath.name, raw, state.img.shape)
                            state.base_mask_name = fpath.name
                        print(f"[Loaded Local Mask] {fpath.name}", flush=True)
                        self._send_json({"ok": True, "mask_name": fpath.name})
                    else:
                        img = load_image_from_bytes(fpath.name, raw, state.threshold)
                        with state.lock:
                            state.img = img
                            state.image_name = fpath.name
                            state.base_mask = None
                            state.base_mask_name = ""
                        print(f"[Loaded Local Image] {fpath.name} shape={img.shape}", flush=True)
                        self._send_json({"ok": True, "width": img.shape[1], "height": img.shape[0], "image_name": fpath.name})
                    return

                if parsed.path == "/api/export":
                    with state.lock:
                        if state.img is None:
                            raise ValueError("No detector image loaded.")
                        ops = body.get("ops", [])
                        prefix = body.get("prefix", f"{Path(state.image_name).stem}_mask")
                        scale = body.get("scale", "ln")
                        cmap = body.get("cmap", "rainbow")
                        p_low = float(body.get("p_low", 1.0))
                        p_high = float(body.get("p_high", 99.5))
                        transpose_hdf = bool(body.get("transpose_hdf", False))
                        use_base = bool(body.get("use_base_mask", True))
                        mask = rasterize_mask(state.img.shape, state.base_mask if use_base else None, ops)
                        res = save_export_bundle(
                            img=state.img, mask=mask, ops=ops, out_dir=state.out_dir, prefix=prefix,
                            scale=scale, cmap_name=cmap, p_low=p_low, p_high=p_high,
                            transpose_hdf=transpose_hdf,
                        )
                    exported_list = [x for x in (res["hdf_name"], res["npy_name"], res["jpg_name"]) if x]
                    print(f"[Exported] {', '.join(exported_list)} (masked {res['masked_pct']}%)", flush=True)
                    self._send_json({"ok": True, **res})
                    return

                self._send_json({"ok": False, "error": "Not found"}, code=404)
            except Exception as exc:
                print(f"[ERROR POST] {parsed.path}: {exc}", flush=True)
                self._send_json({"ok": False, "error": str(exc)}, code=400)

    return Handler


# ==============================================================================
# 4. Embedded Single-Page HTML5 Canvas Plus Frontend (Select / Move / Resize)
# ==============================================================================

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>XPCS Mask Editor Plus</title>
<style>
  :root {
    --bg:#0f172a; --panel:#1e293b; --card:#162033; --border:#334155;
    --text:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --danger:#ef4444;
  }
  * { box-sizing:border-box; margin:0; padding:0; }
  body {
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Microsoft YaHei",sans-serif;
    background:var(--bg); color:var(--text); height:100vh; display:flex; flex-direction:column; overflow:hidden;
  }
  header {
    height:46px; background:var(--panel); border-bottom:1px solid var(--border);
    display:flex; align-items:center; justify-content:space-between; padding:0 16px; flex-shrink:0;
  }
  header .title { font-weight:700; font-size:15px; letter-spacing:.2px; display:flex; align-items:center; gap:8px; }
  .badge { font-size:11px; padding:2px 7px; border-radius:999px; background:#0284c7; color:#fff; font-weight:600; }
  header .status-bar { font-size:12px; color:var(--muted); display:flex; gap:14px; align-items:center; }
  .main { display:flex; flex:1; min-height:0; }
  aside {
    width:310px; background:var(--panel); border-right:1px solid var(--border);
    padding:12px; overflow-y:auto; display:flex; flex-direction:column; gap:11px; flex-shrink:0;
  }
  .sec { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:10px; }
  .sec h3 { font-size:11.5px; text-transform:uppercase; letter-spacing:.6px; color:var(--accent); margin-bottom:8px; }
  .btn-row { display:flex; gap:6px; flex-wrap:wrap; }
  button, label.btn {
    flex:1; min-width:58px; padding:6px 7px; border-radius:6px; border:1px solid var(--border);
    background:#0f172a; color:var(--text); font-size:12px; font-weight:600; cursor:pointer;
    text-align:center; transition:all .12s; user-select:none;
  }
  button:hover, label.btn:hover { border-color:var(--accent); background:#1e293b; }
  button.active { background:var(--accent); color:#0b1220; border-color:var(--accent); }
  button.mode-erase.active { background:var(--warn); color:#111827; border-color:var(--warn); }
  button.primary { background:var(--ok); color:#052e16; border-color:var(--ok); }
  button.primary:hover { filter:brightness(1.08); }
  button.danger { background:#7f1d1d; border-color:#991b1b; color:#fecaca; }
  button:disabled { opacity:.4; cursor:not-allowed; }
  input[type=file] { display:none; }
  input[type=text], input[type=number], select {
    width:100%; padding:5px 7px; border-radius:6px; border:1px solid var(--border);
    background:#0f172a; color:var(--text); font-size:12px;
  }
  .row { display:flex; align-items:center; justify-content:space-between; gap:6px; margin-top:6px; font-size:12px; }
  input[type=range] { flex:1; accent-color:var(--accent); }
  .canvas-wrap { flex:1; position:relative; background:#090d16; overflow:hidden; display:flex; align-items:center; justify-content:center; }
  canvas { display:block; width:100%; height:100%; cursor:crosshair; }
  .hud {
    position:absolute; left:12px; bottom:12px; background:rgba(15,23,42,.88);
    border:1px solid var(--border); padding:6px 10px; border-radius:6px;
    font-size:12px; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; pointer-events:none;
  }
  .hint { font-size:11px; color:var(--muted); line-height:1.45; }
  .toast { margin-top:6px; font-size:11.5px; line-height:1.45; color:#bbf7d0; word-break:break-all; }
  .toast a { color:var(--accent); text-decoration:underline; margin-right:8px; }
  .shape-list { max-height:150px; overflow-y:auto; display:flex; flex-direction:column; gap:4px; margin-top:6px; }
  .shape-item {
    display:flex; align-items:center; justify-content:space-between; gap:4px;
    padding:4px 6px; border-radius:5px; border:1px solid var(--border); background:#0f172a;
    font-size:11.5px; cursor:pointer;
  }
  .shape-item.selected { border-color:var(--accent); background:#0c2d48; }
  .shape-item .label { flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .shape-item .mini { flex:0 0 auto; min-width:auto; padding:2px 6px; font-size:11px; }
  .prop-grid { display:grid; grid-template-columns:1fr 1fr; gap:6px; margin-top:6px; }
  .prop-grid label { font-size:11px; color:var(--muted); display:flex; flex-direction:column; gap:2px; }
</style>
</head>
<body>
<header>
  <div class="title">XPCS Mask Editor <span class="badge">PLUS</span> <span style="font-weight:400;color:#94a3b8;font-size:12px;">Move / Resize / Undo</span></div>
  <div class="status-bar">
    <span id="fileInfo">No file loaded</span>
    <span id="shapeCount">Shapes: 0</span>
  </div>
</header>

<div class="main">
  <aside>
    <div class="sec">
      <h3>1. Data &amp; Base Mask</h3>
      <div class="btn-row">
        <label class="btn">Load Image<input id="imgFile" type="file" accept=".spe,.fits,.fit,.fts,.npy,.png,.jpg,.tif,.tiff" /></label>
        <label class="btn">Load Mask<input id="maskFile" type="file" accept=".hdf,.h5,.npy" /></label>
      </div>
      <div class="row">
        <select id="localImgSel" title="Quick-load file from folder"><option value="">-- Folder files --</option></select>
        <button id="btnLoadLocal" style="flex:0 0 auto;min-width:52px;">Open</button>
      </div>
      <div id="loadStatus" class="toast"></div>
      <div class="row">
        <label style="display:flex;align-items:center;gap:6px;cursor:pointer;">
          <input id="useBaseMask" type="checkbox" checked /> Keep loaded base mask
        </label>
      </div>
    </div>

    <div class="sec">
      <h3>2. Tools (Draw / Edit)</h3>
      <div class="btn-row">
        <button id="toolSelect" title="Select, Move & Resize shapes (V)">Select (V)</button>
        <button id="toolRect" class="active" title="Draw Rectangle (R)">Rect (R)</button>
        <button id="toolCircle" title="Draw Circle (C)">Circle (C)</button>
      </div>
      <div class="btn-row" style="margin-top:6px;">
        <button id="toolPoly" title="Draw Polygon (P, double-click to close)">Poly (P)</button>
        <button id="toolPan" title="Pan view (H or Right-drag)">Pan (H)</button>
      </div>
      <div class="btn-row" style="margin-top:8px;">
        <button id="modeAdd" class="active">+ Mask (遮挡)</button>
        <button id="modeErase" class="mode-erase">- Erase (擦除)</button>
      </div>
      <div class="row">
        <label style="display:flex;align-items:center;gap:6px;cursor:pointer;">
          <input id="autoSelect" type="checkbox" checked /> 画完自动选中以平移/缩放
        </label>
      </div>
      <div class="btn-row" style="margin-top:8px;">
        <button id="btnUndo" disabled>↶ Undo</button>
        <button id="btnRedo" disabled>↷ Redo</button>
        <button id="btnResetView">Fit (0)</button>
      </div>
      <div class="hint" style="margin-top:7px;">
        • <b>Select (V)</b>: 拖内部<b>平移</b>，拖蓝白锚点<b>缩放/改形</b><br/>
        • <b>方向键</b>: 1px 微调 (Shift=10px) · <b>+/-</b>: 缩放 · <b>Del</b>: 删除<br/>
        • <b>滚轮</b>: 缩放画布 · <b>右键/空格拖拽</b>: 平移画布
      </div>
    </div>

    <div class="sec">
      <h3>3. Selected Shape &amp; Layers</h3>
      <div id="selProps" class="hint">未选中图形（切到 Select (V) 或点击下方列表）</div>
      <div class="btn-row" style="margin-top:6px;">
        <button id="btnDupSel" disabled>Duplicate (Ctrl+D)</button>
        <button id="btnDelSel" class="danger" disabled>Delete</button>
      </div>
      <div id="shapeList" class="shape-list"></div>
      <div class="btn-row" style="margin-top:6px;">
        <button id="btnClear" class="danger">Clear All Shapes</button>
      </div>
    </div>

    <div class="sec">
      <h3>4. Display</h3>
      <div class="row">
        <span>Scale</span>
        <select id="selScale" style="width:130px;">
          <option value="ln" selected>ln(I + 1)</option>
          <option value="linear">Linear</option>
        </select>
      </div>
      <div class="row">
        <span>Colormap</span>
        <select id="selCmap" style="width:130px;">
          <option value="rainbow" selected>rainbow</option>
          <option value="inferno">inferno</option>
          <option value="viridis">viridis</option>
          <option value="gray">gray</option>
        </select>
      </div>
      <div class="row">
        <span>Min%</span><input id="pLow" type="range" min="0" max="50" step="0.5" value="1" /><span id="pLowVal" style="width:34px;text-align:right;">1%</span>
      </div>
      <div class="row">
        <span>Max%</span><input id="pHigh" type="range" min="60" max="100" step="0.5" value="99.5" /><span id="pHighVal" style="width:38px;text-align:right;">99.5%</span>
      </div>
      <div class="row">
        <span>Mask α</span><input id="maskAlpha" type="range" min="0.2" max="1.0" step="0.05" value="0.8" /><span id="maskAlphaVal" style="width:34px;text-align:right;">0.80</span>
      </div>
    </div>

    <div class="sec">
      <h3>5. Export (.hdf + .npy + .jpg)</h3>
      <input id="exportPrefix" type="text" placeholder="custom_mask" />
      <div class="row">
        <label style="display:flex;align-items:center;gap:6px;cursor:pointer;">
          <input id="transposeHdf" type="checkbox" /> Transpose HDF (Nika)
        </label>
      </div>
      <div class="btn-row" style="margin-top:8px;">
        <button id="btnExport" class="primary">Export Mask Bundle</button>
      </div>
      <div id="exportResult" class="toast"></div>
    </div>
  </aside>

  <div class="canvas-wrap" id="wrap">
    <canvas id="view"></canvas>
    <div class="hud" id="hud">x: -, y: - | I: - | Zoom: 100%</div>
  </div>
</div>

<script>
(() => {
  const canvas = document.getElementById("view");
  const ctx = canvas.getContext("2d");
  const wrap = document.getElementById("wrap");
  const maskCanvas = document.createElement("canvas");
  const mctx = maskCanvas.getContext("2d");

  let imgEl = null;
  let baseMaskEl = null;
  let imgW = 0, imgH = 0;

  let zoom = 1.0, offsetX = 0, offsetY = 0;

  // Tool & state
  let tool = "rect";       // select | rect | circle | poly | pan
  let mode = "add";        // add | erase
  let ops = [];            // vector shape list
  let selectedIdx = -1;    // currently selected shape index
  let undoStack = [];      // deep-copied snapshots of ops
  let redoStack = [];

  // Interactive drag state
  let draggingNew = false;
  let panning = false;
  let spaceDown = false;
  let startDet = null;
  let currDet = null;
  let panStart = null;
  let polyPts = [];

  // Transform drag state for selected shape
  let editDrag = null; // { kind: "move" | "handle", handleId, startDet, origOp, snapshotTaken }

  const cloneOps = (arr) => JSON.parse(JSON.stringify(arr));
  const detToCanvasY = (y) => (imgH - 1 - y);
  const canvasToDetY = (cy) => (imgH - 1 - cy);

  function screenToDet(sx, sy) {
    return { x: (sx - offsetX) / zoom, y: canvasToDetY((sy - offsetY) / zoom) };
  }
  function detToScreen(dx, dy) {
    return { x: offsetX + dx * zoom, y: offsetY + detToCanvasY(dy) * zoom };
  }

  // ---- Snapshot-based Undo / Redo ----
  function saveSnapshot() {
    undoStack.push(cloneOps(ops));
    if (undoStack.length > 150) undoStack.shift();
    redoStack = [];
    updateButtons();
  }

  function undo() {
    if (!undoStack.length) return;
    redoStack.push(cloneOps(ops));
    ops = undoStack.pop();
    if (selectedIdx >= ops.length) selectedIdx = ops.length - 1;
    rebuildMaskCanvas();
  }

  function redo() {
    if (!redoStack.length) return;
    undoStack.push(cloneOps(ops));
    ops = redoStack.pop();
    if (selectedIdx >= ops.length) selectedIdx = ops.length - 1;
    rebuildMaskCanvas();
  }

  function fitView() {
    if (!imgW || !imgH) return;
    const cw = canvas.width, ch = canvas.height;
    zoom = Math.min((cw - 24) / imgW, (ch - 24) / imgH);
    offsetX = (cw - imgW * zoom) / 2;
    offsetY = (ch - imgH * zoom) / 2;
    draw();
  }

  function resizeCanvas() {
    canvas.width = wrap.clientWidth;
    canvas.height = wrap.clientHeight;
    draw();
  }
  window.addEventListener("resize", resizeCanvas);

  // ---- Geometry & Handle Helpers ----
  function getShapeHandles(op) {
    if (!op) return [];
    if (op.type === "circle") {
      return [
        { id: "e", x: op.cx + op.r, y: op.cy, cursor: "ew-resize" },
        { id: "w", x: op.cx - op.r, y: op.cy, cursor: "ew-resize" },
        { id: "n", x: op.cx, y: op.cy + op.r, cursor: "ns-resize" },
        { id: "s", x: op.cx, y: op.cy - op.r, cursor: "ns-resize" },
      ];
    }
    if (op.type === "rect") {
      const x0 = Math.min(op.x0, op.x1), x1 = Math.max(op.x0, op.x1);
      const y0 = Math.min(op.y0, op.y1), y1 = Math.max(op.y0, op.y1);
      const xm = (x0 + x1) / 2, ym = (y0 + y1) / 2;
      return [
        { id: "nw", x: x0, y: y1, cursor: "nwse-resize" },
        { id: "n",  x: xm, y: y1, cursor: "ns-resize" },
        { id: "ne", x: x1, y: y1, cursor: "nesw-resize" },
        { id: "e",  x: x1, y: ym, cursor: "ew-resize" },
        { id: "se", x: x1, y: y0, cursor: "nwse-resize" },
        { id: "s",  x: xm, y: y0, cursor: "ns-resize" },
        { id: "sw", x: x0, y: y0, cursor: "nesw-resize" },
        { id: "w",  x: x0, y: ym, cursor: "ew-resize" },
      ];
    }
    if (op.type === "poly" && op.points) {
      return op.points.map((pt, idx) => ({ id: "v" + idx, idx, x: pt[0], y: pt[1], cursor: "move" }));
    }
    return [];
  }

  function hitTestHandle(sx, sy, op) {
    const handles = getShapeHandles(op);
    for (const h of handles) {
      const sp = detToScreen(h.x, h.y);
      if (Math.hypot(sx - sp.x, sy - sp.y) <= 9) return h;
    }
    return null;
  }

  function pointInPoly(px, py, pts) {
    let inside = false;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const xi = pts[i][0], yi = pts[i][1];
      const xj = pts[j][0], yj = pts[j][1];
      const intersect = ((yi > py) !== (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi);
      if (intersect) inside = !inside;
    }
    return inside;
  }

  function hitTestShape(pt, op) {
    if (op.type === "circle") {
      return Math.hypot(pt.x - op.cx, pt.y - op.cy) <= op.r;
    }
    if (op.type === "rect") {
      const x0 = Math.min(op.x0, op.x1), x1 = Math.max(op.x0, op.x1);
      const y0 = Math.min(op.y0, op.y1), y1 = Math.max(op.y0, op.y1);
      return pt.x >= x0 && pt.x <= x1 && pt.y >= y0 && pt.y <= y1;
    }
    if (op.type === "poly" && op.points && op.points.length >= 3) {
      return pointInPoly(pt.x, pt.y, op.points);
    }
    return false;
  }

  function findTopShapeAt(pt) {
    for (let i = ops.length - 1; i >= 0; i--) {
      if (hitTestShape(pt, ops[i])) return i;
    }
    return -1;
  }

  function translateOp(op, dx, dy) {
    if (op.type === "circle") { op.cx += dx; op.cy += dy; }
    else if (op.type === "rect") { op.x0 += dx; op.x1 += dx; op.y0 += dy; op.y1 += dy; }
    else if (op.type === "poly") { op.points = op.points.map(([x, y]) => [x + dx, y + dy]); }
  }

  function scaleOp(op, deltaPx) {
    if (op.type === "circle") {
      op.r = Math.max(1, op.r + deltaPx);
    } else if (op.type === "rect") {
      const x0 = Math.min(op.x0, op.x1), x1 = Math.max(op.x0, op.x1);
      const y0 = Math.min(op.y0, op.y1), y1 = Math.max(op.y0, op.y1);
      const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
      const hw = Math.max(1, (x1 - x0) / 2 + deltaPx);
      const hh = Math.max(1, (y1 - y0) / 2 + deltaPx);
      op.x0 = cx - hw; op.x1 = cx + hw; op.y0 = cy - hh; op.y1 = cy + hh;
    } else if (op.type === "poly" && op.points.length >= 3) {
      const cx = op.points.reduce((s, p) => s + p[0], 0) / op.points.length;
      const cy = op.points.reduce((s, p) => s + p[1], 0) / op.points.length;
      const avgR = Math.max(5, op.points.reduce((s, p) => s + Math.hypot(p[0] - cx, p[1] - cy), 0) / op.points.length);
      const factor = Math.max(0.1, (avgR + deltaPx) / avgR);
      op.points = op.points.map(([x, y]) => [cx + (x - cx) * factor, cy + (y - cy) * factor]);
    }
  }

  // ---- Offscreen Mask Raster & Main Render ----
  function rebuildMaskCanvas() {
    if (imgW && imgH) {
      maskCanvas.width = imgW;
      maskCanvas.height = imgH;
      mctx.clearRect(0, 0, imgW, imgH);
      if (baseMaskEl && document.getElementById("useBaseMask").checked) {
        mctx.drawImage(baseMaskEl, 0, 0, imgW, imgH);
      }
      for (const op of ops) {
        mctx.save();
        if (op.mode === "erase") {
          mctx.globalCompositeOperation = "destination-out";
          mctx.fillStyle = "rgba(0,0,0,1)";
        } else {
          mctx.globalCompositeOperation = "source-over";
          mctx.fillStyle = "#9ca3af";
        }
        mctx.beginPath();
        if (op.type === "rect") {
          const x0 = Math.min(op.x0, op.x1), x1 = Math.max(op.x0, op.x1);
          const cy0 = detToCanvasY(Math.max(op.y0, op.y1));
          const cy1 = detToCanvasY(Math.min(op.y0, op.y1));
          mctx.rect(x0, cy0, (x1 - x0) + 1, (cy1 - cy0) + 1);
        } else if (op.type === "circle") {
          mctx.arc(op.cx, detToCanvasY(op.cy), op.r, 0, Math.PI * 2);
        } else if (op.type === "poly" && op.points.length >= 3) {
          mctx.moveTo(op.points[0][0], detToCanvasY(op.points[0][1]));
          for (let i = 1; i < op.points.length; i++) {
            mctx.lineTo(op.points[i][0], detToCanvasY(op.points[i][1]));
          }
          mctx.closePath();
        }
        mctx.fill();
        mctx.restore();
      }
    }
    updateButtons();
    renderShapeList();
    renderSelectedProps();
    draw();
  }

  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!imgEl) {
      ctx.fillStyle = "#64748b";
      ctx.font = "15px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Click 'Load Image', pick from folder dropdown, or drag & drop .spe/.fits here", canvas.width / 2, canvas.height / 2);
      return;
    }

    ctx.save();
    ctx.imageSmoothingEnabled = zoom < 1.5;
    ctx.drawImage(imgEl, offsetX, offsetY, imgW * zoom, imgH * zoom);

    ctx.globalAlpha = parseFloat(document.getElementById("maskAlpha").value);
    ctx.drawImage(maskCanvas, offsetX, offsetY, imgW * zoom, imgH * zoom);
    ctx.globalAlpha = 1.0;

    // Draw selected shape highlight + control handles
    if (selectedIdx >= 0 && selectedIdx < ops.length) {
      const op = ops[selectedIdx];
      ctx.save();
      ctx.strokeStyle = op.mode === "erase" ? "#fbbf24" : "#38bdf8";
      ctx.lineWidth = 2.0;
      ctx.setLineDash([6, 4]);
      if (op.type === "circle") {
        const c = detToScreen(op.cx, op.cy);
        ctx.beginPath();
        ctx.arc(c.x, c.y, op.r * zoom, 0, Math.PI * 2);
        ctx.stroke();
        // Center crosshair
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.moveTo(c.x - 6, c.y); ctx.lineTo(c.x + 6, c.y);
        ctx.moveTo(c.x, c.y - 6); ctx.lineTo(c.x, c.y + 6);
        ctx.stroke();
      } else if (op.type === "rect") {
        const p0 = detToScreen(Math.min(op.x0, op.x1), Math.max(op.y0, op.y1));
        const p1 = detToScreen(Math.max(op.x0, op.x1), Math.min(op.y0, op.y1));
        ctx.strokeRect(p0.x, p0.y, p1.x - p0.x, p1.y - p0.y);
      } else if (op.type === "poly" && op.points.length >= 3) {
        ctx.beginPath();
        const s0 = detToScreen(op.points[0][0], op.points[0][1]);
        ctx.moveTo(s0.x, s0.y);
        for (let i = 1; i < op.points.length; i++) {
          const si = detToScreen(op.points[i][0], op.points[i][1]);
          ctx.lineTo(si.x, si.y);
        }
        ctx.closePath();
        ctx.stroke();
      }
      // Handles
      ctx.setLineDash([]);
      for (const h of getShapeHandles(op)) {
        const sp = detToScreen(h.x, h.y);
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = "#0284c7";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(sp.x, sp.y, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
      ctx.restore();
    }

    // Live drawing preview
    const strokeColor = mode === "erase" ? "#f59e0b" : "#ffffff";
    const fillColor = mode === "erase" ? "rgba(245,158,11,0.25)" : "rgba(156,163,175,0.45)";
    ctx.strokeStyle = strokeColor;
    ctx.fillStyle = fillColor;
    ctx.lineWidth = 1.8;
    ctx.setLineDash([6, 4]);

    if (draggingNew && startDet && currDet) {
      if (tool === "rect") {
        const p0 = detToScreen(Math.min(startDet.x, currDet.x), Math.max(startDet.y, currDet.y));
        const p1 = detToScreen(Math.max(startDet.x, currDet.x), Math.min(startDet.y, currDet.y));
        ctx.fillRect(p0.x, p0.y, p1.x - p0.x, p1.y - p0.y);
        ctx.strokeRect(p0.x, p0.y, p1.x - p0.x, p1.y - p0.y);
      } else if (tool === "circle") {
        const r = Math.hypot(currDet.x - startDet.x, currDet.y - startDet.y);
        const c = detToScreen(startDet.x, startDet.y);
        ctx.beginPath();
        ctx.arc(c.x, c.y, r * zoom, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    } else if (tool === "poly" && polyPts.length > 0) {
      ctx.beginPath();
      const s0 = detToScreen(polyPts[0].x, polyPts[0].y);
      ctx.moveTo(s0.x, s0.y);
      for (let i = 1; i < polyPts.length; i++) {
        const si = detToScreen(polyPts[i].x, polyPts[i].y);
        ctx.lineTo(si.x, si.y);
      }
      if (currDet) {
        const sc = detToScreen(currDet.x, currDet.y);
        ctx.lineTo(sc.x, sc.y);
      }
      ctx.stroke();
      for (const p of polyPts) {
        const sp = detToScreen(p.x, p.y);
        ctx.fillStyle = "#38bdf8";
        ctx.fillRect(sp.x - 3, sp.y - 3, 6, 6);
      }
    }
    ctx.restore();
  }

  // ---- Sidebar Layers & Numeric Property Editor ----
  function formatOpLabel(op, idx) {
    const sign = op.mode === "erase" ? "−" : "+";
    if (op.type === "circle") return `#${idx + 1} ${sign} Circle (${Math.round(op.cx)}, ${Math.round(op.cy)}, r=${Math.round(op.r)})`;
    if (op.type === "rect") {
      const w = Math.round(Math.abs(op.x1 - op.x0)), h = Math.round(Math.abs(op.y1 - op.y0));
      return `#${idx + 1} ${sign} Rect (${Math.round(Math.min(op.x0, op.x1))}, ${Math.round(Math.min(op.y0, op.y1))}, ${w}×${h})`;
    }
    if (op.type === "poly") return `#${idx + 1} ${sign} Poly (${op.points.length} pts)`;
    return `#${idx + 1} ${op.type}`;
  }

  function renderShapeList() {
    const list = document.getElementById("shapeList");
    list.innerHTML = "";
    ops.forEach((op, idx) => {
      const item = document.createElement("div");
      item.className = "shape-item" + (idx === selectedIdx ? " selected" : "");
      item.onclick = () => { selectedIdx = idx; setTool("select"); rebuildMaskCanvas(); };

      const lbl = document.createElement("span");
      lbl.className = "label";
      lbl.textContent = formatOpLabel(op, idx);

      const btnMode = document.createElement("button");
      btnMode.className = "mini";
      btnMode.textContent = op.mode === "erase" ? "−" : "+";
      btnMode.title = "Toggle +Mask / -Erase";
      btnMode.onclick = (e) => {
        e.stopPropagation();
        saveSnapshot();
        op.mode = op.mode === "erase" ? "add" : "erase";
        rebuildMaskCanvas();
      };

      const btnDel = document.createElement("button");
      btnDel.className = "mini danger";
      btnDel.textContent = "×";
      btnDel.onclick = (e) => {
        e.stopPropagation();
        saveSnapshot();
        ops.splice(idx, 1);
        if (selectedIdx === idx) selectedIdx = -1;
        else if (selectedIdx > idx) selectedIdx--;
        rebuildMaskCanvas();
      };

      item.append(lbl, btnMode, btnDel);
      list.appendChild(item);
    });
  }

  function renderSelectedProps() {
    const box = document.getElementById("selProps");
    const hasSel = selectedIdx >= 0 && selectedIdx < ops.length;
    document.getElementById("btnDupSel").disabled = !hasSel;
    document.getElementById("btnDelSel").disabled = !hasSel;
    if (!hasSel) {
      box.innerHTML = `<span class="hint">未选中图形（切到 Select (V) 或点击下方列表）</span>`;
      return;
    }
    const op = ops[selectedIdx];
    if (op.type === "circle") {
      box.innerHTML = `
        <div class="prop-grid">
          <label>Center X<input id="propCx" type="number" step="1" value="${op.cx.toFixed(1)}" /></label>
          <label>Center Y<input id="propCy" type="number" step="1" value="${op.cy.toFixed(1)}" /></label>
          <label>Radius R<input id="propR" type="number" step="1" min="1" value="${op.r.toFixed(1)}" /></label>
        </div>`;
      const bind = (id, key, minVal = -1e9) => {
        const el = document.getElementById(id);
        el.onchange = () => {
          const v = parseFloat(el.value);
          if (!Number.isFinite(v)) return;
          saveSnapshot();
          op[key] = Math.max(minVal, v);
          rebuildMaskCanvas();
        };
      };
      bind("propCx", "cx"); bind("propCy", "cy"); bind("propR", "r", 1);
    } else if (op.type === "rect") {
      const x0 = Math.min(op.x0, op.x1), x1 = Math.max(op.x0, op.x1);
      const y0 = Math.min(op.y0, op.y1), y1 = Math.max(op.y0, op.y1);
      box.innerHTML = `
        <div class="prop-grid">
          <label>X0<input id="propX0" type="number" step="1" value="${x0.toFixed(1)}" /></label>
          <label>Y0<input id="propY0" type="number" step="1" value="${y0.toFixed(1)}" /></label>
          <label>Width<input id="propW" type="number" step="1" min="1" value="${(x1 - x0).toFixed(1)}" /></label>
          <label>Height<input id="propH" type="number" step="1" min="1" value="${(y1 - y0).toFixed(1)}" /></label>
        </div>`;
      const applyRect = () => {
        const nx0 = parseFloat(document.getElementById("propX0").value);
        const ny0 = parseFloat(document.getElementById("propY0").value);
        const nw = Math.max(1, parseFloat(document.getElementById("propW").value));
        const nh = Math.max(1, parseFloat(document.getElementById("propH").value));
        if (![nx0, ny0, nw, nh].every(Number.isFinite)) return;
        saveSnapshot();
        op.x0 = nx0; op.x1 = nx0 + nw; op.y0 = ny0; op.y1 = ny0 + nh;
        rebuildMaskCanvas();
      };
      ["propX0", "propY0", "propW", "propH"].forEach((id) => { document.getElementById(id).onchange = applyRect; });
    } else if (op.type === "poly") {
      box.innerHTML = `<span class="hint">Polygon (${op.points.length} vertices) — 拖内部平移，拖顶点调整形状</span>`;
    }
  }

  function updateButtons() {
    document.getElementById("btnUndo").disabled = undoStack.length === 0;
    document.getElementById("btnRedo").disabled = redoStack.length === 0;
    document.getElementById("shapeCount").textContent = `Shapes: ${ops.length}`;
  }

  function setTool(t) {
    tool = t;
    polyPts = [];
    for (const [id, name] of [["toolSelect","select"],["toolRect","rect"],["toolCircle","circle"],["toolPoly","poly"],["toolPan","pan"]]) {
      document.getElementById(id).classList.toggle("active", name === t);
    }
    canvas.style.cursor = t === "pan" ? "grab" : (t === "select" ? "default" : "crosshair");
    draw();
  }

  function setMode(m) {
    mode = m;
    document.getElementById("modeAdd").classList.toggle("active", m === "add");
    document.getElementById("modeErase").classList.toggle("active", m === "erase");
  }

  function duplicateSelected() {
    if (selectedIdx < 0 || selectedIdx >= ops.length) return;
    saveSnapshot();
    const copyOp = cloneOps(ops[selectedIdx]);
    translateOp(copyOp, 20, 20);
    ops.push(copyOp);
    selectedIdx = ops.length - 1;
    setTool("select");
    rebuildMaskCanvas();
  }

  function deleteSelected() {
    if (selectedIdx < 0 || selectedIdx >= ops.length) return;
    saveSnapshot();
    ops.splice(selectedIdx, 1);
    selectedIdx = Math.min(selectedIdx, ops.length - 1);
    rebuildMaskCanvas();
  }

  // ---- Mouse Interactions ----
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  canvas.addEventListener("mousedown", (e) => {
    if (!imgEl) return;
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;

    if (e.button === 1 || e.button === 2 || tool === "pan" || spaceDown) {
      panning = true;
      panStart = { sx, sy, ox: offsetX, oy: offsetY };
      canvas.style.cursor = "grabbing";
      return;
    }
    if (e.button !== 0) return;

    const pt = screenToDet(sx, sy);

    // 1. Even in draw mode, allow grabbing handles of the currently selected shape directly!
    if (selectedIdx >= 0 && selectedIdx < ops.length) {
      const h = hitTestHandle(sx, sy, ops[selectedIdx]);
      if (h) {
        editDrag = { kind: "handle", handle: h, startDet: pt, origOp: cloneOps(ops[selectedIdx]), snapshotTaken: false };
        return;
      }
    }

    // 2. Select / Move / Resize mode
    if (tool === "select") {
      const hitIdx = findTopShapeAt(pt);
      selectedIdx = hitIdx;
      if (hitIdx >= 0) {
        editDrag = { kind: "move", startDet: pt, origOp: cloneOps(ops[hitIdx]), snapshotTaken: false };
      }
      renderShapeList();
      renderSelectedProps();
      draw();
      return;
    }

    // 3. Draw new shapes
    if (tool === "poly") {
      polyPts.push(pt);
      draw();
      return;
    }
    draggingNew = true;
    startDet = pt;
    currDet = pt;
    draw();
  });

  let pixelTimer = null;
  canvas.addEventListener("mousemove", (e) => {
    if (!imgEl) return;
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;

    if (panning && panStart) {
      offsetX = panStart.ox + (sx - panStart.sx);
      offsetY = panStart.oy + (sy - panStart.sy);
      draw();
      return;
    }

    currDet = screenToDet(sx, sy);

    // Active move/resize drag on selected shape
    if (editDrag && selectedIdx >= 0 && selectedIdx < ops.length) {
      if (!editDrag.snapshotTaken) {
        undoStack.push(cloneOps(ops));
        if (undoStack.length > 150) undoStack.shift();
        redoStack = [];
        editDrag.snapshotTaken = true;
      }
      const op = ops[selectedIdx];
      const orig = editDrag.origOp;
      const dx = currDet.x - editDrag.startDet.x;
      const dy = currDet.y - editDrag.startDet.y;

      if (editDrag.kind === "move") {
        if (op.type === "circle") {
          op.cx = orig.cx + dx; op.cy = orig.cy + dy;
        } else if (op.type === "rect") {
          op.x0 = orig.x0 + dx; op.x1 = orig.x1 + dx;
          op.y0 = orig.y0 + dy; op.y1 = orig.y1 + dy;
        } else if (op.type === "poly") {
          op.points = orig.points.map(([x, y]) => [x + dx, y + dy]);
        }
      } else if (editDrag.kind === "handle") {
        const hid = editDrag.handle.id;
        if (op.type === "circle") {
          op.r = Math.max(1, Math.hypot(currDet.x - orig.cx, currDet.y - orig.cy));
        } else if (op.type === "rect") {
          let x0 = Math.min(orig.x0, orig.x1), x1 = Math.max(orig.x0, orig.x1);
          let y0 = Math.min(orig.y0, orig.y1), y1 = Math.max(orig.y0, orig.y1);
          if (hid.includes("w")) x0 = currDet.x;
          if (hid.includes("e")) x1 = currDet.x;
          if (hid.includes("s")) y0 = currDet.y;
          if (hid.includes("n")) y1 = currDet.y;
          op.x0 = x0; op.x1 = x1; op.y0 = y0; op.y1 = y1;
        } else if (op.type === "poly" && hid.startsWith("v")) {
          const vi = editDrag.handle.idx;
          op.points[vi] = [currDet.x, currDet.y];
        }
      }
      rebuildMaskCanvas();
      return;
    }

    // Hover cursor feedback for handles & shapes
    if (!draggingNew) {
      let cur = tool === "pan" ? "grab" : (tool === "select" ? "default" : "crosshair");
      if (selectedIdx >= 0 && selectedIdx < ops.length) {
        const h = hitTestHandle(sx, sy, ops[selectedIdx]);
        if (h) cur = h.cursor;
        else if (tool === "select" && hitTestShape(currDet, ops[selectedIdx])) cur = "move";
      }
      if (cur === "default" && tool === "select" && findTopShapeAt(currDet) >= 0) cur = "pointer";
      canvas.style.cursor = cur;
    }

    if (draggingNew || (tool === "poly" && polyPts.length > 0)) draw();

    const ix = Math.round(currDet.x), iy = Math.round(currDet.y);
    document.getElementById("hud").textContent = `x: ${ix}, y: ${iy} | Zoom: ${Math.round(zoom * 100)}%`;
    clearTimeout(pixelTimer);
    pixelTimer = setTimeout(async () => {
      if (ix >= 0 && ix < imgW && iy >= 0 && iy < imgH) {
        try {
          const r = await fetch(`/api/pixel?x=${ix}&y=${iy}`);
          const d = await r.json();
          if (d.ok) {
            document.getElementById("hud").textContent = `x: ${d.x}, y: ${d.y} | I: ${d.val} | Zoom: ${Math.round(zoom * 100)}%`;
          }
        } catch (_) {}
      }
    }, 60);
  });

  window.addEventListener("mouseup", () => {
    if (panning) {
      panning = false;
      canvas.style.cursor = tool === "pan" ? "grab" : (tool === "select" ? "default" : "crosshair");
      return;
    }
    if (editDrag) {
      editDrag = null;
      return;
    }
    if (!draggingNew || !startDet || !currDet) return;
    draggingNew = false;
    let added = false;
    if (tool === "rect") {
      if (Math.abs(currDet.x - startDet.x) >= 1 && Math.abs(currDet.y - startDet.y) >= 1) {
        saveSnapshot();
        ops.push({ type: "rect", mode, x0: startDet.x, y0: startDet.y, x1: currDet.x, y1: currDet.y });
        added = true;
      }
    } else if (tool === "circle") {
      const r = Math.hypot(currDet.x - startDet.x, currDet.y - startDet.y);
      if (r >= 1) {
        saveSnapshot();
        ops.push({ type: "circle", mode, cx: startDet.x, cy: startDet.y, r });
        added = true;
      }
    }
    startDet = null;
    if (added) {
      selectedIdx = ops.length - 1;
      if (document.getElementById("autoSelect").checked) setTool("select");
      rebuildMaskCanvas();
    } else {
      draw();
    }
  });

  canvas.addEventListener("dblclick", () => {
    if (tool === "poly" && polyPts.length >= 3) {
      saveSnapshot();
      ops.push({ type: "poly", mode, points: polyPts.map((p) => [p.x, p.y]) });
      polyPts = [];
      selectedIdx = ops.length - 1;
      if (document.getElementById("autoSelect").checked) setTool("select");
      rebuildMaskCanvas();
    }
  });

  canvas.addEventListener("wheel", (e) => {
    if (!imgEl) return;
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
    const newZoom = Math.min(Math.max(zoom * factor, 0.1), 40.0);
    offsetX = sx - (sx - offsetX) * (newZoom / zoom);
    offsetY = sy - (sy - offsetY) * (newZoom / zoom);
    zoom = newZoom;
    draw();
  }, { passive: false });

  // ---- Keyboard Shortcuts ----
  window.addEventListener("keydown", (e) => {
    if (document.activeElement && ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    const key = e.key.toLowerCase();
    if (e.code === "Space") { spaceDown = true; canvas.style.cursor = "grab"; }
    else if ((e.ctrlKey || e.metaKey) && key === "z") { e.preventDefault(); e.shiftKey ? redo() : undo(); }
    else if ((e.ctrlKey || e.metaKey) && key === "y") { e.preventDefault(); redo(); }
    else if ((e.ctrlKey || e.metaKey) && key === "d") { e.preventDefault(); duplicateSelected(); }
    else if (key === "v") setTool("select");
    else if (key === "r") setTool("rect");
    else if (key === "c") setTool("circle");
    else if (key === "p") setTool("poly");
    else if (key === "h") setTool("pan");
    else if (e.key === "0") fitView();
    else if (e.key === "Escape") { polyPts = []; draggingNew = false; editDrag = null; selectedIdx = -1; rebuildMaskCanvas(); }
    else if (e.key === "Enter" && tool === "poly" && polyPts.length >= 3) {
      saveSnapshot();
      ops.push({ type: "poly", mode, points: polyPts.map((p) => [p.x, p.y]) });
      polyPts = [];
      selectedIdx = ops.length - 1;
      if (document.getElementById("autoSelect").checked) setTool("select");
      rebuildMaskCanvas();
    } else if ((e.key === "Delete" || e.key === "Backspace") && selectedIdx >= 0) {
      e.preventDefault();
      deleteSelected();
    } else if (selectedIdx >= 0 && ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)) {
      e.preventDefault();
      const step = e.shiftKey ? 10 : 1;
      const dx = e.key === "ArrowLeft" ? -step : (e.key === "ArrowRight" ? step : 0);
      const dy = e.key === "ArrowUp" ? step : (e.key === "ArrowDown" ? -step : 0);
      saveSnapshot();
      translateOp(ops[selectedIdx], dx, dy);
      rebuildMaskCanvas();
    } else if (selectedIdx >= 0 && (e.key === "+" || e.key === "=" || e.key === "]" || e.key === "-" || e.key === "_" || e.key === "[")) {
      e.preventDefault();
      const step = e.shiftKey ? 5 : 1;
      const delta = (e.key === "+" || e.key === "=" || e.key === "]") ? step : -step;
      saveSnapshot();
      scaleOp(ops[selectedIdx], delta);
      rebuildMaskCanvas();
    }
  });
  window.addEventListener("keyup", (e) => {
    if (e.code === "Space") { spaceDown = false; canvas.style.cursor = tool === "pan" ? "grab" : (tool === "select" ? "default" : "crosshair"); }
  });

  // ---- UI Bindings ----
  document.getElementById("toolSelect").onclick = () => setTool("select");
  document.getElementById("toolRect").onclick = () => setTool("rect");
  document.getElementById("toolCircle").onclick = () => setTool("circle");
  document.getElementById("toolPoly").onclick = () => setTool("poly");
  document.getElementById("toolPan").onclick = () => setTool("pan");
  document.getElementById("modeAdd").onclick = () => setMode("add");
  document.getElementById("modeErase").onclick = () => setMode("erase");
  document.getElementById("btnUndo").onclick = undo;
  document.getElementById("btnRedo").onclick = redo;
  document.getElementById("btnResetView").onclick = fitView;
  document.getElementById("btnDupSel").onclick = duplicateSelected;
  document.getElementById("btnDelSel").onclick = deleteSelected;
  document.getElementById("btnClear").onclick = () => {
    if (!ops.length) return;
    saveSnapshot();
    ops = [];
    selectedIdx = -1;
    rebuildMaskCanvas();
  };
  document.getElementById("useBaseMask").onchange = rebuildMaskCanvas;
  document.getElementById("maskAlpha").oninput = (e) => {
    document.getElementById("maskAlphaVal").textContent = parseFloat(e.target.value).toFixed(2);
    draw();
  };

  async function refreshImage(resetZoom = false) {
    const scale = document.getElementById("selScale").value;
    const cmap = document.getElementById("selCmap").value;
    const pLow = document.getElementById("pLow").value;
    const pHigh = document.getElementById("pHigh").value;
    const resp = await fetch(`/api/state?scale=${scale}&cmap=${cmap}&p_low=${pLow}&p_high=${pHigh}`);
    const data = await resp.json();
    if (!resp.ok || data.ok === false) throw new Error(data.error || `HTTP ${resp.status}`);
    if (!data.loaded) { draw(); return; }

    imgW = data.width;
    imgH = data.height;
    document.getElementById("fileInfo").textContent = `${data.image_name} (${imgW}×${imgH})${data.base_mask_name ? " | Base: " + data.base_mask_name : ""}`;
    if (!document.getElementById("exportPrefix").value) {
      document.getElementById("exportPrefix").value = data.default_prefix;
    }

    const im = new Image();
    im.onload = () => {
      imgEl = im;
      if (data.base_mask_b64) {
        const bm = new Image();
        bm.onload = () => { baseMaskEl = bm; rebuildMaskCanvas(); if (resetZoom) fitView(); };
        bm.src = "data:image/png;base64," + data.base_mask_b64;
      } else {
        baseMaskEl = null;
        rebuildMaskCanvas();
        if (resetZoom) fitView();
      }
    };
    im.src = "data:image/png;base64," + data.png_b64;
  }

  document.getElementById("selScale").onchange = () => refreshImage(false);
  document.getElementById("selCmap").onchange = () => refreshImage(false);
  document.getElementById("pLow").oninput = (e) => { document.getElementById("pLowVal").textContent = e.target.value + "%"; };
  document.getElementById("pHigh").oninput = (e) => { document.getElementById("pHighVal").textContent = e.target.value + "%"; };
  document.getElementById("pLow").onchange = () => refreshImage(false);
  document.getElementById("pHigh").onchange = () => refreshImage(false);

  const loadStatusEl = document.getElementById("loadStatus");
  function setLoadStatus(msg, isError = false) {
    loadStatusEl.style.color = isError ? "#fca5a5" : "#bae6fd";
    loadStatusEl.textContent = msg;
  }

  async function uploadImageFile(f) {
    if (!f) return;
    setLoadStatus(`Loading ${f.name} (${(f.size / 1048576).toFixed(2)} MB)...`);
    try {
      const buf = await f.arrayBuffer();
      const resp = await fetch(`/api/upload_image?filename=${encodeURIComponent(f.name)}`, {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: buf,
      });
      const text = await resp.text();
      let d;
      try { d = JSON.parse(text); } catch (_) { throw new Error(text || `HTTP ${resp.status}`); }
      if (!resp.ok || !d.ok) throw new Error(d.error || `HTTP ${resp.status}`);
      ops = []; undoStack = []; redoStack = []; selectedIdx = -1;
      document.getElementById("exportPrefix").value = f.name.replace(/\.[^.]+$/, "") + "_mask";
      await refreshImage(true);
      setLoadStatus(`✓ Loaded ${f.name} (${d.width}×${d.height})`);
    } catch (err) {
      setLoadStatus(`✗ Load failed: ${err.message}`, true);
      alert("Load failed: " + err.message);
    }
  }

  async function uploadMaskFile(f) {
    if (!f) return;
    setLoadStatus(`Loading mask ${f.name}...`);
    try {
      const buf = await f.arrayBuffer();
      const resp = await fetch(`/api/upload_mask?filename=${encodeURIComponent(f.name)}`, {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: buf,
      });
      const text = await resp.text();
      let d;
      try { d = JSON.parse(text); } catch (_) { throw new Error(text || `HTTP ${resp.status}`); }
      if (!resp.ok || !d.ok) throw new Error(d.error || `HTTP ${resp.status}`);
      await refreshImage(false);
      setLoadStatus(`✓ Loaded mask ${f.name}`);
    } catch (err) {
      setLoadStatus(`✗ Mask load failed: ${err.message}`, true);
      alert("Mask load failed: " + err.message);
    }
  }

  document.getElementById("imgFile").onchange = async (e) => {
    const f = e.target.files[0];
    try { await uploadImageFile(f); } finally { e.target.value = ""; }
  };
  document.getElementById("maskFile").onchange = async (e) => {
    const f = e.target.files[0];
    try { await uploadMaskFile(f); } finally { e.target.value = ""; }
  };

  wrap.addEventListener("dragover", (e) => { e.preventDefault(); });
  wrap.addEventListener("drop", async (e) => {
    e.preventDefault();
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (!f) return;
    const low = f.name.toLowerCase();
    if (low.endsWith(".hdf") || low.endsWith(".h5")) await uploadMaskFile(f);
    else await uploadImageFile(f);
  });

  async function refreshLocalFiles() {
    try {
      const r = await fetch("/api/local_files");
      const d = await r.json();
      const sel = document.getElementById("localImgSel");
      sel.innerHTML = `<option value="">-- Folder (${d.images.length}) --</option>`;
      for (const name of d.images) {
        const opt = document.createElement("option");
        opt.value = name;
        opt.textContent = name;
        sel.appendChild(opt);
      }
    } catch (_) {}
  }

  document.getElementById("btnLoadLocal").onclick = async () => {
    const name = document.getElementById("localImgSel").value;
    if (!name) return;
    setLoadStatus(`Opening ${name}...`);
    try {
      const resp = await fetch("/api/load_local", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ kind: "image", path: name }),
      });
      const d = await resp.json();
      if (!resp.ok || !d.ok) throw new Error(d.error || `HTTP ${resp.status}`);
      ops = []; undoStack = []; redoStack = []; selectedIdx = -1;
      document.getElementById("exportPrefix").value = name.replace(/\.[^.]+$/, "") + "_mask";
      await refreshImage(true);
      setLoadStatus(`✓ Loaded ${name} (${d.width}×${d.height})`);
    } catch (err) {
      setLoadStatus(`✗ Open failed: ${err.message}`, true);
      alert("Open failed: " + err.message);
    }
  };

  document.getElementById("btnExport").onclick = async () => {
    if (!imgEl) { alert("Please load an image first."); return; }
    const btn = document.getElementById("btnExport");
    btn.disabled = true;
    btn.textContent = "Exporting...";
    try {
      const resp = await fetch("/api/export", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ops,
          prefix: document.getElementById("exportPrefix").value || "custom_mask",
          scale: document.getElementById("selScale").value,
          cmap: document.getElementById("selCmap").value,
          p_low: parseFloat(document.getElementById("pLow").value),
          p_high: parseFloat(document.getElementById("pHigh").value),
          transpose_hdf: document.getElementById("transposeHdf").checked,
          use_base_mask: document.getElementById("useBaseMask").checked,
        }),
      });
      const d = await resp.json();
      if (!resp.ok || !d.ok) throw new Error(d.error || "Export failed");
      let links = "";
      if (d.hdf_saved && d.hdf_name) {
        links += `<a href="/api/download?file=${encodeURIComponent(d.hdf_name)}">${d.hdf_name}</a>`;
      }
      links += `<a href="/api/download?file=${encodeURIComponent(d.npy_name)}">${d.npy_name}</a>`;
      links += `<a href="/api/download?file=${encodeURIComponent(d.jpg_name)}">${d.jpg_name}</a>`;
      const warn = d.hdf_saved ? "" : `<br/><span style="color:#fcd34d;">(${d.hdf_note || "h5py not installed, skipped .hdf"})</span>`;
      document.getElementById("exportResult").innerHTML = `✓ Saved (${d.masked_pct}% masked):<br/>${links}${warn}`;
    } catch (err) {
      document.getElementById("exportResult").innerHTML = `<span style="color:#fca5a5;">Error: ${err.message}</span>`;
    } finally {
      btn.disabled = false;
      btn.textContent = "Export Mask Bundle";
    }
  };

  resizeCanvas();
  refreshLocalFiles();
  refreshImage(true);
})();
</script>
</body>
</html>
"""


# ==============================================================================
# 5. CLI Entry Point
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=None,
                        help="Optional .spe / .fits / .npy image to preload")
    parser.add_argument("--image", dest="image_opt", type=Path, default=None,
                        help="Optional .spe / .fits / .npy image to preload (alias)")
    parser.add_argument("--mask", type=Path, default=None,
                        help="Optional existing .hdf / .npy mask to preload")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output directory (default: cwd if it has data files, else script dir)")
    parser.add_argument("--threshold", type=float, default=6.5e4,
                        help="Upper saturation threshold cleaned to 0 (default: 65000)")
    parser.add_argument("--host", type=str, default="127.0.0.1",
                        help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765,
                        help="Port number (default: 8765; 0 for auto)")
    parser.add_argument("--no-browser", action="store_true",
                        help="Do not auto-open browser (useful over SSH port forwarding)")
    args = parser.parse_args()

    if args.out_dir is not None:
        out_dir = args.out_dir
    else:
        cwd = Path.cwd()
        script_dir = Path(__file__).resolve().parent
        data_exts = {".spe", ".fits", ".fit", ".fts", ".npy", ".hdf", ".h5"}
        cwd_has_data = any(f.is_file() and f.suffix.lower() in data_exts for f in cwd.iterdir())
        out_dir = cwd if cwd_has_data else script_dir

    img_path = args.image_opt or args.image
    if img_path is None:
        spes = sorted(out_dir.glob("*.spe"))
        if len(spes) == 1:
            img_path = spes[0]

    state = MaskAppState(out_dir=out_dir, threshold=args.threshold)
    state.load_initial(img_path, args.mask)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}"

    print(f"XPCS Mask Editor Plus running at: {url}", flush=True)
    if state.image_name:
        print(f"Preloaded image: {state.image_name} {state.img.shape}", flush=True)
    print(f"Working/Export folder: {out_dir.resolve()}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()