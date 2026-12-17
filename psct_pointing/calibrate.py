"""Calibration: focal-plane frames + record_tracking logs -> offset tables -> pointing model (YAML) -> plots."""
from __future__ import annotations

import datetime as dt
import glob
import os

import numpy as np
import pandas as pd

from . import common as C
from . import focal_plane as F
from . import plots


def process_night(night, cfg, outdir, log=print):
    folder = C.resolve(night["folder"])
    raws = sorted(glob.glob(os.path.join(folder, "*.raw")))
    trk_files = C.find_record_tracking(folder)
    if not trk_files:
        raise FileNotFoundError(f"{folder}: no record_tracking log (CSV with current_RA, current_tracking_error_t)")
    trk = C.load_record_tracking(trk_files)
    log(f"[{night['name']}] {len(raws)} frames, tracking log: {', '.join(os.path.basename(p) for p in trk_files)}")

    cam, tcfg = cfg["camera"], cfg["time"]
    ppm = cam["mm_per_arcmin"] / cam["mm_per_pixel"]
    rows, frames = [], []
    for k, path in enumerate(raws):
        name = os.path.basename(path)
        t = C.local_time_from_filename(name, tcfg["local_to_utc_hours"])
        row = dict(night=night["name"], image=name, time_utc=t)
        # tracking state at the frame time
        i = int(np.argmin(np.abs((trk.t - t).dt.total_seconds().to_numpy())))
        gap = abs((trk.t.iloc[i] - t).total_seconds())
        row.update(tracking_gap_s=round(gap, 1), tracking=bool(trk.tracking.iloc[i]),
                   req_ra_app=trk.ra.iloc[i], req_dec_app=trk.dec.iloc[i],
                   enc_az=trk.enc_az.iloc[i], enc_el=trk.enc_el.iloc[i])
        m = F.measure_frame(path, cam)
        row.update(n_leds=m["n_led"], led_rms_pix=m.get("led_rms", np.nan))
        if "centre" in m:
            row.update(center_x=m["centre"][0], center_y=m["centre"][1])
        status = m["reason"] if not m["ok"] else ""
        if m["ok"]:
            s = m["star"]
            dx, dy = s["x"] - m["centre"][0], s["y"] - m["centre"][1]
            sky_el, sky_east = F.pixel_to_sky(dx, dy, cam)          # star - centre, arcmin
            row.update(star_x=s["x"], star_y=s["y"], star_npix=s["npix"], star_a=s["a"], star_b=s["b"],
                       dx_pix=dx, dy_pix=dy,
                       # Owen's numbers (his overlay orientation) for comparison only
                       owen_dEl_arcmin=-dx / ppm, owen_dEast_arcmin=-dy / ppm)
            # pointing offset: camera centre - star (the star is the requested position)
            row.update(d_el_deg=-sky_el / 60.0, d_east_deg=-sky_east / 60.0)
            if np.hypot(sky_el, sky_east) > cam["max_offset_arcmin"]:
                status = f"offset {np.hypot(sky_el, sky_east):.0f}' > max"
        if gap > tcfg["max_tracking_gap_s"]:
            status = status or f"no tracking row within {tcfg['max_tracking_gap_s']} s"
        elif not row["tracking"]:
            status = status or "telescope not tracking"
        row["status"] = status or "ok"
        rows.append(row)
        frames.append(m)
        log(f"  [{k + 1:2d}/{len(raws)}] {t:%Y-%m-%d %H:%M:%S} UTC  "
            + (f"dEl {row['d_el_deg'] * 60:+6.1f}'  dEast {row['d_east_deg'] * 60:+6.1f}'  " if "d_el_deg" in row else " " * 32)
            + row["status"])

    df = pd.DataFrame(rows)
    # requested position (apparent RA/Dec of date) -> alt-az at the frame time
    az, el = C.apparent_radec_to_altaz(df.req_ra_app.to_numpy(), df.req_dec_app.to_numpy(), df.time_utc)
    df["req_az"], df["req_el"] = az, el
    if "d_el_deg" in df:
        df["d_az_deg"] = df.d_east_deg / np.cos(np.deg2rad(df.req_el))
        df["boresight_el"] = df.req_el + df.d_el_deg
        df["boresight_az"] = (df.req_az + df.d_az_deg) % 360
    df["enc_minus_req_el_arcmin"] = (df.enc_el - df.req_el) * 60
    df["enc_minus_req_east_arcmin"] = (((df.enc_az - df.req_az + 180) % 360 - 180)
                                       * np.cos(np.deg2rad(df.req_el)) * 60)
    return df, frames


COLUMNS = ["night", "image", "time_utc", "status", "req_ra_app", "req_dec_app", "req_el", "req_az",
           "enc_el", "enc_az", "d_el_deg", "d_east_deg", "d_az_deg", "boresight_el", "boresight_az",
           "dx_pix", "dy_pix", "star_x", "star_y", "star_npix", "star_a", "star_b", "center_x", "center_y",
           "n_leds", "led_rms_pix", "tracking", "tracking_gap_s", "enc_minus_req_el_arcmin",
           "enc_minus_req_east_arcmin", "owen_dEl_arcmin", "owen_dEast_arcmin"]


def run(config_path, log=print, per_image=None, kind=None, l_max=None, model_file=None):
    cfg = C.load_yaml(config_path)
    if per_image is not None:
        cfg.setdefault("plots", {})["per_image"] = per_image
    cfg["model"] = dict(cfg.get("model") or {})
    if kind is not None:
        cfg["model"]["kind"] = kind
    if l_max is not None:
        cfg["model"]["l_max"] = l_max
    if model_file is not None:
        cfg["model_file"] = model_file
    outdir = C.resolve(cfg.get("output_dir", "output"))
    os.makedirs(outdir, exist_ok=True)
    tables = {}
    for night in cfg["nights"]:
        df, frames = process_night(night, cfg, outdir, log)
        df = df.reindex(columns=[c for c in COLUMNS if c in df.columns])
        csv = os.path.join(outdir, f"pointing_offsets_{night['name']}.csv")
        df.to_csv(csv, index=False, float_format="%.6f")
        log(f"[{night['name']}] wrote {csv}  ({(df.status == 'ok').sum()} good of {len(df)})")
        tables[night["name"]] = df
        if cfg.get("plots", {}).get("per_image", True):
            plots.per_image(df, frames, cfg, os.path.join(outdir, "frames", night["name"]),
                            os.path.join(outdir, f"frames_{night['name']}.pdf"))
        del frames

    allp = pd.concat(tables.values(), ignore_index=True)
    allp.to_csv(os.path.join(outdir, "pointing_offsets_all.csv"), index=False, float_format="%.6f")
    good = allp[allp.status == "ok"].reset_index(drop=True)
    mc = cfg.get("model", {}) or {}
    kind, l_max = C.model_kind(mc.get("kind", "spherical")), int(mc.get("l_max", 1))
    n_par = len(C.design(kind, 45.0, 45.0, l_max)[2])
    if 2 * len(good) < 3 * n_par:
        raise RuntimeError(f"only {len(good)} good frames; not enough to fit the {n_par}-parameter {kind} model")

    model = C.PointingModel.fit(good.req_el, good.req_az, good.d_el_deg, good.d_east_deg,
                                kind=kind, l_max=l_max, clip_sigma=mc.get("clip_sigma", 4.0))
    d_el, d_east = model(good.req_az, good.req_el)
    good["model_d_el_deg"], good["model_d_east_deg"] = d_el, d_east
    good["used_in_fit"] = model.used
    r_el, r_east = (good.d_el_deg - d_el)[model.used] * 60, (good.d_east_deg - d_east)[model.used] * 60
    cam = cfg["camera"]
    meta = {
        "fit": {
            "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "nights": {n: str(x["folder"]) for n, x in zip(tables, cfg["nights"])},
            "n_frames": int(len(allp)), "n_good": int(len(good)), "n_used": int(model.used.sum()),
            "clipped_images": good.image[~model.used].tolist(),
            "rms_arcmin": {"d_el": round(float(np.sqrt(np.mean(r_el ** 2))), 3),
                           "d_east": round(float(np.sqrt(np.mean(r_east ** 2))), 3)},
            "leave_one_out_rms_arcmin": {"d_el": round(model.loo_rms_arcmin[0], 3),
                                         "d_east": round(model.loo_rms_arcmin[1], 3)},
            "n_parameters": len(model.coef),
            "range_deg": {"el": [round(float(good.req_el.min()), 2), round(float(good.req_el.max()), 2)],
                          "az": [round(float(good.req_az.min()), 2), round(float(good.req_az.max()), 2)]},
        },
        "focal_plane_ccd": {k: cam[k] for k in ("mm_per_pixel", "mm_per_arcmin", "el_axis", "east_axis",
                                                 "mirror_center", "center_offset")},
    }
    model_file = C.resolve(cfg.get("model_file", os.path.join(outdir, "pointing_model.yaml")))
    model.to_yaml(model_file, meta)
    good.to_csv(os.path.join(outdir, "pointing_offsets_fit.csv"), index=False, float_format="%.6f")
    log(f"model {kind}{f' l_max={l_max}' if kind == 'spherical' else ''} ({len(model.coef)} parameters): "
        f"{model.used.sum()} frames used, rms dEl {meta['fit']['rms_arcmin']['d_el']}' "
        f"dEast {meta['fit']['rms_arcmin']['d_east']}'; leave-one-out "
        f"{meta['fit']['leave_one_out_rms_arcmin']['d_el']}' / {meta['fit']['leave_one_out_rms_arcmin']['d_east']}'"
        f"  -> {model_file}")

    if cfg.get("plots", {}).get("summary", True):
        ref = {k: C.resolve(v) for k, v in (cfg.get("reference_csv") or {}).items()}
        files = plots.summary(allp, good, model, ref, cfg, os.path.join(outdir, "diagnostics"))
        log(f"diagnostics: {len(files)} plots in {os.path.join(outdir, 'diagnostics')}")
    return model_file
