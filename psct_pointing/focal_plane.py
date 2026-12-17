"""Measure the star-image offset from the camera centre in one focal-plane CCD frame.

This reproduces Owen's pipeline (focal_plane_refactor `process_raw` + focal_plane_overlay `cli.py
--ignore-skycam`, copies in ../owen_focal_plane_scripts) without needing either package:

1. read the 2592x1944 Mono8 .raw frame
2. find the 8 LEDs near their reference positions (threshold 150, search radius 70 px)
3. map the reference camera centre onto this frame with a similarity transform fitted to the LEDs
4. detect sources (5 sigma above a 64x64-mesh background, >= 32 pixels) and take the one with the
   largest A*B inside +-80 px of the centre as the star (optionally skipping trails, max_elongation)
5. turn star - centre (pixels) into an on-sky offset with the plate scale and the image orientation

`sep` is used for background and detection if it is installed (as in Owen's pipeline);
otherwise an equivalent numpy/scipy implementation is used.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

try:
    import sep  # optional
except Exception:  # pragma: no cover
    sep = None

AXES = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0), "+y": (0.0, 1.0), "-y": (0.0, -1.0)}


def read_raw(path, rows=1944, cols=2592):
    data = np.fromfile(path, dtype=np.uint8)
    if data.size != rows * cols:
        raise ValueError(f"{path}: {data.size} bytes, expected {rows}x{cols}")
    return data.reshape(rows, cols).astype(np.float32)


# ------------------------------------------------------------------ LEDs and camera centre
def led_centroids(image, reference, threshold=150.0, search_radius=70.0, min_pixels=5):
    """Centroid of the largest above-threshold blob near each reference LED (NaN if none)."""
    out = np.full((len(reference), 2), np.nan)
    ny, nx = image.shape
    for i, (x0, y0) in enumerate(reference):
        xa, xb = max(0, int(x0 - search_radius)), min(nx, int(x0 + search_radius))
        ya, yb = max(0, int(y0 - search_radius)), min(ny, int(y0 + search_radius))
        crop = image[ya:yb, xa:xb]
        lab, n = ndi.label(crop > threshold)
        if n == 0:
            continue
        sizes = ndi.sum(np.ones_like(crop), lab, index=np.arange(1, n + 1))
        k = int(np.argmax(sizes)) + 1
        if sizes[k - 1] < min_pixels:
            continue
        cy, cx = ndi.center_of_mass(crop, lab, k)
        out[i] = (cx + xa, cy + ya)
    return out


def similarity_fit(src, dst):
    """dst ~= s R src + t (rotation, uniform scale, shift). Returns 2x3 matrix and rms (px)."""
    ok = np.all(np.isfinite(src), 1) & np.all(np.isfinite(dst), 1)
    S, D = src[ok], dst[ok]
    ms, md = S.mean(0), D.mean(0)
    U, sig, Vt = np.linalg.svd((D - md).T @ (S - ms))
    E = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ E @ Vt
    s = np.trace(np.diag(sig) @ E) / ((S - ms) ** 2).sum()
    t = md - s * R @ ms
    M = np.c_[s * R, t]
    rms = float(np.sqrt(np.mean(np.sum((S @ M[:, :2].T + M[:, 2] - D) ** 2, 1))))
    return M, rms


def apply(M, xy):
    """Apply a 2x3 transform to points of shape (2,) or (n, 2)."""
    return np.asarray(xy, float) @ M[:, :2].T + M[:, 2]


# ------------------------------------------------------------------ background and sources
def background(image, box=64, filt=3):
    """(background map, global rms) like sep.Background / SExtractor."""
    if sep is not None:
        b = sep.Background(np.ascontiguousarray(image), bw=box, bh=box, fw=filt, fh=filt)
        return b.back(), float(b.globalrms)
    ny, nx = image.shape
    gy, gx = int(np.ceil(ny / box)), int(np.ceil(nx / box))
    mesh = np.zeros((gy, gx))
    rms = np.zeros((gy, gx))
    for j in range(gy):
        for i in range(gx):
            v = image[j * box:(j + 1) * box, i * box:(i + 1) * box].ravel().astype(float)
            for _ in range(10):                         # clip at +-3 sigma around the median until stable
                m, sd = np.median(v), np.std(v)
                keep = np.abs(v - m) < 3 * sd if sd > 0 else np.ones(v.size, bool)
                if keep.all():
                    break
                v = v[keep]
            mean, med, sd = np.mean(v), np.median(v), np.std(v)
            # SExtractor/sep: mode estimate unless the distribution is too skewed, then the median
            mesh[j, i] = med if sd == 0 or abs(mean - med) / sd >= 0.3 else 2.5 * med - 1.5 * mean
            rms[j, i] = sd
    mesh = ndi.median_filter(mesh, size=filt)
    rms = ndi.median_filter(rms, size=filt)
    back = ndi.zoom(mesh, (ny / gy, nx / gx), order=1)[:ny, :nx]
    return back, float(np.mean(rms))


def detect(sub, rms, thresh=5.0, minarea=32):
    """Sources in a background-subtracted image -> list of dicts (x, y, a, b, theta, flux, peak, npix)."""
    if sep is not None:
        objs = sep.extract(np.ascontiguousarray(sub, dtype=np.float32), thresh, err=rms, minarea=minarea,
                           deblend_nthresh=32, deblend_cont=0.9, clean=True, clean_param=1.0)
        return [dict(x=float(o["x"]), y=float(o["y"]), a=float(o["a"]), b=float(o["b"]),
                     theta=float(np.rad2deg(o["theta"])), flux=float(o["flux"]), peak=float(o["peak"]),
                     npix=int(o["npix"])) for o in objs]
    kern = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], float)    # sep's default 3x3 filter
    kern /= kern.sum()
    filt = ndi.convolve(sub, kern, mode="nearest")
    # (sep thresholds the matched-filtered image at thresh x its own noise, i.e. lower; without sep's
    # deblending and cleaning that merges noise into the star, so the raw-image noise is used here)
    lab, n = ndi.label(filt > thresh * rms)
    out = []
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        m = lab[sl] == k
        if m.sum() < minarea:
            continue
        yy, xx = np.nonzero(m)
        w = np.clip(sub[sl][m], 0, None)
        if w.sum() <= 0:
            continue
        x = (xx * w).sum() / w.sum()
        y = (yy * w).sum() / w.sum()
        cxx = (w * (xx - x) ** 2).sum() / w.sum()
        cyy = (w * (yy - y) ** 2).sum() / w.sum()
        cxy = (w * (xx - x) * (yy - y)).sum() / w.sum()
        ev, evec = np.linalg.eigh([[cxx, cxy], [cxy, cyy]])
        out.append(dict(x=x + sl[1].start, y=y + sl[0].start, a=float(np.sqrt(max(ev[1], 0))),
                        b=float(np.sqrt(max(ev[0], 0))),
                        theta=float(np.degrees(np.arctan2(evec[1, 1], evec[0, 1]))),
                        flux=float(sub[sl][m].sum()), peak=float(sub[sl][m].max()), npix=int(m.sum())))
    return out


# ------------------------------------------------------------------ one frame
def measure_frame(path, cam):
    """-> dict with LED fit, camera centre, selected star and its offset from the centre."""
    img = read_raw(path, cam["rows"], cam["cols"])
    ref_leds = np.asarray(cam["led_coordinates"], float)
    leds = led_centroids(img, ref_leds, cam["led_threshold"], cam["led_search_radius"])
    n_led = int(np.all(np.isfinite(leds), 1).sum())
    res = dict(image=img, leds=leds, n_led=n_led, ok=False, reason="")
    if n_led < cam["min_leds"]:
        res["reason"] = f"only {n_led} LEDs found"
        return res
    # similarity fit; drop the worst LED while any is > led_outlier_pix off (like cv2's RANSAC in Owen's code)
    use = np.all(np.isfinite(leds), 1)
    while True:
        M, led_rms = similarity_fit(ref_leds[use], leds[use])
        resid = np.hypot(*(apply(M, ref_leds) - leds).T)
        worst = np.nanargmax(np.where(use, resid, -1))
        if resid[worst] <= cam.get("led_outlier_pix", 3.0) or use.sum() <= cam["min_leds"]:
            break
        use[worst] = False
    centre = apply(M, np.asarray(cam["mirror_center"], float) + np.asarray(cam["center_offset"], float))
    res.update(M=M, led_rms=led_rms, n_led_used=int(use.sum()), led_used=use,
               led_scale=float(np.sqrt(abs(np.linalg.det(M[:, :2])))), centre=centre)
    if led_rms > cam["max_led_rms_pix"]:
        res["reason"] = f"LED fit rms {led_rms:.1f} px"
        return res

    back, rms = background(img, cam["bkg_box"], cam["bkg_filter"])
    h = int(cam["roi_halfwidth"] + 60)
    xa, ya = max(0, int(centre[0] - h)), max(0, int(centre[1] - h))
    sub = (img - back)[ya:int(centre[1] + h), xa:int(centre[0] + h)]
    srcs = detect(sub, rms, cam["detect_sigma"], cam["min_area"])
    for s in srcs:
        s["x"] += xa
        s["y"] += ya
    roi = [s for s in srcs if abs(s["x"] - centre[0]) <= cam["roi_halfwidth"]
           and abs(s["y"] - centre[1]) <= cam["roi_halfwidth"]
           and (not cam.get("max_elongation") or s["a"] <= cam["max_elongation"] * max(s["b"], 1e-3))]
    res.update(sources=srcs, bkg_rms=rms)
    if not roi:
        res["reason"] = "no source within the ROI around the camera centre"
        return res
    star = max(roi, key=lambda s: s["a"] * s["b"])        # Owen: largest-area centroid
    res.update(star=star, ok=True)
    return res


def pixel_to_sky(dx, dy, cam):
    """star - centre in pixels -> star - centre on the sky (d_el, d_east) in arcmin."""
    ppm = cam["mm_per_arcmin"] / cam["mm_per_pixel"]               # pixels per arcmin
    e_el, e_east = np.array(AXES[cam["el_axis"]]), np.array(AXES[cam["east_axis"]])
    v = np.array([dx, dy], float)
    return float(v @ e_el) / ppm, float(v @ e_east) / ppm
