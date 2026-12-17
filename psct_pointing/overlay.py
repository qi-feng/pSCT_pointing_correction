"""Blind cross-check: predicted star positions overlaid on the pSCT star movies (csv_files).

The prediction uses only
  * the calibrated pointing model (output/pointing_model.yaml),
  * the requested RA/Dec from the tracking logs (record_tracking preferred, skycam otherwise),
  * the frame timestamps.
From csv_files only the movie frames (runX_star_matched/runX_image_frames.npy) and their
timestamps (rows of runX_star_matched/runX_center_offsets.csv with a value) are read; nothing
measured in the movies feeds the prediction.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from . import analysis as A
from . import common as C

MRK421 = ("Mrk 421", 166.113808, 38.208833)


# ------------------------------------------------------------------ inputs
def load_tracks(tracking_dir):
    """All requested-position logs in a folder -> {"record_tracking": Track|None, "skycam": Track|None}."""
    rec_files, sky_files = [], []
    for p in sorted(glob.glob(os.path.join(tracking_dir, "*.txt"))):
        head = open(p, errors="ignore").readline()
        if "current_RA" in head and "current_tracking_error_t" in head:
            rec_files.append(p)
        elif "trackingRA" in head:
            sky_files.append(p)
    tracks = {"record_tracking": None, "skycam": None}
    if rec_files:
        d = C.load_record_tracking(rec_files)
        d = d[d.tracking].dropna(subset=["ra", "dec"])
        tracks["record_tracking"] = A.Track(d.t, d.ra.to_numpy(), d.dec.to_numpy(), "record_tracking")
    parts = []
    for p in sky_files:
        try:
            d = pd.read_csv(p).dropna(subset=["trackingRA", "trackingDec"])
        except Exception:
            continue
        d["t"] = pd.to_datetime(d.Timestamp, format="%Y-%m-%d_%H:%M:%S.%f", utc=True, errors="coerce")
        parts.append(d.dropna(subset=["t"])[["t", "trackingRA", "trackingDec"]])
    if parts:
        d = pd.concat(parts).drop_duplicates("t").sort_values("t")
        tracks["skycam"] = A.Track(d.t, d.trackingRA.to_numpy(), d.trackingDec.to_numpy(), "skycam")
    return tracks


def list_runs(csv_dir):
    return sorted({os.path.basename(p)[3:9] for p in glob.glob(os.path.join(csv_dir, "run*_star_matched"))})


def load_movie(csv_dir, run):
    """Frames, their UTC timestamps (rows of center_offsets.csv that have a value) and all of the
    run's timestamps (every row, with or without a frame)."""
    d = os.path.join(csv_dir, f"run{run}_star_matched")
    co = pd.read_csv(os.path.join(d, f"run{run}_center_offsets.csv"))
    # time_abs (unix seconds) keeps the sub-second part that time_utc drops
    t_all = pd.to_datetime(co["time_abs"], unit="s", utc=True) if "time_abs" in co \
        else pd.to_datetime(co["time_utc"], utc=True)
    t = t_all[co.x_c.notna()]
    if len(t) == 0:
        raise ValueError("no frame timestamps")
    frames = np.load(os.path.join(d, f"run{run}_image_frames.npy"))
    if len(t) != len(frames):
        raise ValueError(f"{len(frames)} frames but {len(t)} timestamps")
    return frames, C.to_time(t), C.to_time(t_all)


def write_positions(pos, path, objects=None):
    """Same layout as csv_files runX_estimated_positions_mrk421.csv:
    index, name, x_mm_predicted, y_mm_predicted, time_abs, time_utc (+ pixel and sky columns)."""
    p = pos if objects is None else pos[pos.name.isin(objects)]
    t = pd.to_datetime(p.time_utc, utc=True)
    out = pd.DataFrame({"name": p.name.str.replace(" ", "", regex=False).to_numpy(),
                        "x_mm_predicted": p.x_mm.to_numpy(), "y_mm_predicted": p.y_mm.to_numpy(),
                        "time_abs": (t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(),
                        "time_utc": t.dt.strftime("%Y-%m-%dT%H:%M:%S").to_numpy(),
                        "x_pix": p.x_pix.to_numpy(), "y_pix": p.y_pix.to_numpy(), "on_camera": p.on_camera.to_numpy(),
                        "mag": p.mag.to_numpy(), "ra": p.ra.to_numpy(), "dec": p.dec.to_numpy(),
                        "az": p.az.to_numpy(), "el": p.el.to_numpy()})
    out.to_csv(path, float_format="%.6f")


def requested_track(tracks, times, max_gap_s):
    """First log (record_tracking, then skycam) that covers every frame time."""
    for name in ("record_tracking", "skycam"):
        trk = tracks.get(name)
        if trk is None:
            continue
        r, d = trk.radec_app(times, max_gap_s)
        if np.isfinite(r).all():
            return trk, name
    return None, "none"


# ------------------------------------------------------------------ drawing
def _draw(ax, img, i, times, pos, dense, cam, title):
    ax.clear()
    v = img[np.isfinite(img)]
    lo, hi = (np.percentile(v, 1), np.percentile(v, 99.7)) if v.size else (0, 1)
    n = cam["npix"]
    # movie frames are stored the other way round: rotate 180 deg so +Az is left and +El is down
    ax.imshow(np.rot90(img, 2), origin="lower", extent=[0, n, 0, n], cmap="gray", vmin=lo, vmax=hi)
    t = times[i]
    for name, g in dense.groupby("name", sort=False):
        col = "cyan" if name == MRK421[0] else "#ffd23f"
        ax.plot(g.x_pix, g.y_pix, "-", color=col, lw=0.8, alpha=0.6)
    now = pos[pos.time_utc == t]
    for _, r in now.iterrows():
        if not (-5 < r.x_pix < n + 5 and -5 < r.y_pix < n + 5):
            continue
        mrk = r["name"] == MRK421[0]
        col = "cyan" if mrk else "#ffd23f"
        ms = 14 if mrk else float(np.clip(16 - 1.6 * (r.mag - 4), 6, 16))
        ax.plot(r.x_pix, r.y_pix, "o", mfc="none", mec=col, ms=ms, mew=1.6)
        if mrk or r.mag <= 6.5:
            ax.text(r.x_pix + 2, r.y_pix + 2, r["name"], color=col, fontsize=7)
    ax.plot(cam["x0"], cam["y0"], "+", color="white", ms=10)
    ax.set_xlim(0, n); ax.set_ylim(0, n); ax.set_aspect("equal")
    ax.set_xlabel("pixel  (+Az to the left)"); ax.set_ylabel("pixel  (+El down)")
    ax.set_title(f"{title}\nframe {i + 1}/{len(times)}  {t.strftime('%Y-%m-%d %H:%M:%S')} UTC", fontsize=9)


# ------------------------------------------------------------------ main loop
def run(csv_dir, tracking_dir, out_dir, model_file=None, runs=None, maglim=7.5, radius_deg=6.5,
        max_gap_s=120.0, fps=2, log=print):
    model = A.load_model(model_file)
    log(f"pointing model: {model_file or A.DEFAULT_MODEL}")
    tracks = load_tracks(tracking_dir)
    for k, trk in tracks.items():
        log(f"  {k}: " + ("none" if trk is None else
                         f"{len(trk.t)} rows {trk.t[0].iso[:16]} .. {trk.t[-1].iso[:16]} UTC"))
    pred_dir = os.path.join(out_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    cam = A.PSCT_CAMERA
    rows = []
    for rn in runs or list_runs(csv_dir):
        try:
            frames, times, t_all = load_movie(csv_dir, rn)
        except Exception as e:
            log(f"run{rn}: skipped ({e})"); continue
        if len(frames) == 0:
            log(f"run{rn}: skipped (no movie frames)"); continue
        trk, src = requested_track(tracks, times, max_gap_s)
        if trk is None:
            log(f"run{rn}: skipped (no requested RA/Dec within {max_gap_s:.0f} s of every frame)"); continue

        objs = A.bright_stars(trk.radec_icrs(times[0]), radius_deg, maglim)
        objs = pd.concat([A.objects_table([MRK421]), objs], ignore_index=True)
        # predictions at every timestamp of the run (NaN where no requested RA/Dec is logged nearby)
        bore_all = trk.boresight(t_all, model, max_gap_s)
        pos_all = A.camera_positions(t_all, bore_all, objs)
        bore = trk.boresight(times, model, max_gap_s)
        pos = A.camera_positions(times, bore, objs)
        # smooth tracks between the first and last frame (same model, same log)
        tden = A.time_grid(times[0], times[-1], max(5.0, (times[-1] - times[0]).sec / 150)) \
            if len(times) > 1 else times
        dense = A.camera_positions(tden, trk.boresight(tden, model, max_gap_s), objs)

        bore_all.to_csv(os.path.join(pred_dir, f"run{rn}_predicted_boresight.csv"), index=False, float_format="%.6f")
        write_positions(pos_all, os.path.join(pred_dir, f"run{rn}_predicted_positions_mrk421.csv"), [MRK421[0]])
        write_positions(pos_all, os.path.join(pred_dir, f"run{rn}_predicted_positions_all.csv"))

        tlist = list(bore.time_utc)
        pos = pos.copy(); pos["time_utc"] = pd.to_datetime(pos.time_utc, utc=True)
        title = f"run{rn}: predicted (pointing model + requested RA/Dec from {src})"
        gif = os.path.join(out_dir, f"run{rn}_predicted.gif")
        fig, ax = plt.subplots(figsize=(6.4, 6.9))
        ani = FuncAnimation(fig, lambda i: _draw(ax, frames[i], i, tlist, pos, dense, cam, title),
                            frames=len(frames))
        ani.save(gif, writer=PillowWriter(fps=fps))
        plt.close(fig)

        rows.append(dict(run=rn, frames=len(frames), start_utc=tlist[0].strftime("%Y-%m-%d %H:%M:%S"),
                         end_utc=tlist[-1].strftime("%Y-%m-%d %H:%M:%S"), requested_from=src,
                         ra_app=round(float(bore.ra_app.median()), 4), dec_app=round(float(bore.dec_app.median()), 4),
                         el=round(float(bore.el.median()), 1), az=round(float(bore.az.median()), 1),
                         model_d_el_arcmin=round(float(bore.d_el_arcmin.median()), 1),
                         model_d_east_arcmin=round(float(bore.d_east_arcmin.median()), 1),
                         gif=os.path.basename(gif)))
        log(f"run{rn}: {len(frames)} frames, requested RA/Dec from {src} -> {os.path.basename(gif)}")
    summary = pd.DataFrame(rows)
    if len(summary):
        summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    return summary
