"""Diagnostic plots for the calibration."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from . import focal_plane as F  # noqa: E402

NIGHT_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]


def _axis_vectors(cam, length_pix):
    return (np.array(F.AXES[cam["el_axis"]]) * length_pix, np.array(F.AXES[cam["east_axis"]]) * length_pix)


# ------------------------------------------------------------------ one figure per frame
def per_image(df, frames, cfg, png_dir, pdf_path):
    os.makedirs(png_dir, exist_ok=True)
    cam = cfg["camera"]
    ppm = cam["mm_per_arcmin"] / cam["mm_per_pixel"]
    with PdfPages(pdf_path) as pdf:
        for (_, r), m in zip(df.iterrows(), frames):
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
            img = m["image"]
            for ax in (a1, a2):
                ax.imshow(img, origin="upper", cmap="gray", vmin=0, vmax=255 if ax is a1 else 60,
                          interpolation="nearest")
            leds = m["leds"]
            used = m.get("led_used", np.ones(len(leds), bool))
            for i, (x, y) in enumerate(leds):
                if np.isfinite(x):
                    a1.add_patch(plt.Circle((x, y), 25, fill=False, color="cyan" if used[i] else "orange", lw=1.5))
                    a1.text(x + 30, y, f"L{i + 1}", color="cyan" if used[i] else "orange", fontsize=8)
            title = f"{r.night}  {r.time_utc:%Y-%m-%d %H:%M:%S} UTC   [{r.status}]"
            if "centre" in m:
                c = m["centre"]
                for ax in (a1, a2):
                    ax.plot(*c, "+", color="lime", ms=16, mew=2)
                hw = cam["roi_halfwidth"]
                a1.add_patch(plt.Rectangle((c[0] - hw, c[1] - hw), 2 * hw, 2 * hw, fill=False, color="lime",
                                           lw=0.8, ls="--"))
                zc = c.copy()
                if m.get("star") is not None:
                    s = m["star"]
                    zc = 0.5 * (c + np.array([s["x"], s["y"]]))
                    for ax in (a1, a2):
                        ax.add_patch(Ellipse((s["x"], s["y"]), 4 * s["a"], 4 * s["b"], angle=s["theta"],
                                             fill=False, color="red", lw=1.5))
                        ax.annotate("", xy=(s["x"], s["y"]), xytext=tuple(c),
                                    arrowprops=dict(arrowstyle="->", color="magenta", lw=2))
                    if np.isfinite(r.get("d_el_deg", np.nan)):
                        a2.text(0.02, 0.98,
                                f"star - centre: dx={r.dx_pix:+.1f} px, dy={r.dy_pix:+.1f} px\n"
                                f"pointing offset (centre - star):\n"
                                f"  dEl = {r.d_el_deg * 60:+.2f}'   dEast = {r.d_east_deg * 60:+.2f}'\n"
                                f"requested El {r.req_el:.2f}  Az {r.req_az:.2f}",
                                transform=a2.transAxes, va="top", color="w", fontsize=9,
                                bbox=dict(facecolor="k", alpha=0.7))
                # sky directions (+El, +East) at the camera centre, 10 arcmin long
                ve, vn = _axis_vectors(cam, 10 * ppm)
                for v, lab, col in ((ve, "+El", "orange"), (vn, "+East (+Az)", "deepskyblue")):
                    a2.annotate("", xy=tuple(c + v), xytext=tuple(c), arrowprops=dict(arrowstyle="->", color=col, lw=2))
                    a2.text(*(c + 1.15 * v), lab, color=col, fontsize=9, ha="center", va="center", weight="bold")
                zh = 120
                a2.set_xlim(zc[0] - zh, zc[0] + zh)
                a2.set_ylim(zc[1] + zh, zc[1] - zh)
                a1.set_title(f"LEDs {m['n_led']}/8 (rms {m.get('led_rms', np.nan):.2f} px), centre "
                             f"({c[0]:.1f}, {c[1]:.1f})", fontsize=9)
            a2.set_title("zoom (arrows: 10 arcmin on the sky)", fontsize=9)
            fig.suptitle(title + f"\n{r.image}", fontsize=10)
            for ax in (a1, a2):
                ax.set_xlabel("CCD x [pix]")
                ax.set_ylabel("CCD y [pix]")
            fig.tight_layout()
            fig.savefig(os.path.join(png_dir, os.path.splitext(r.image)[0].split("-Mono8-")[-1].replace(":", "_")
                                     + ".png"), dpi=80)
            pdf.savefig(fig, dpi=80)
            plt.close(fig)


# ------------------------------------------------------------------ summary
def _night_colors(nights):
    return {n: NIGHT_COLORS[i % len(NIGHT_COLORS)] for i, n in enumerate(nights)}


def summary(allp, good, model, ref_csv, cfg, outdir):
    os.makedirs(outdir, exist_ok=True)
    nights = list(dict.fromkeys(allp.night))
    for d in (allp, good):     # hours UTC, so nights on different dates share one axis
        t = pd.to_datetime(d.time_utc, utc=True)
        d["hour_utc"] = t.dt.hour + t.dt.minute / 60 + t.dt.second / 3600
    col = _night_colors(nights)
    files = []

    def save(fig, name):
        p = os.path.join(outdir, name)
        fig.savefig(p, dpi=110)
        plt.close(fig)
        files.append(p)

    used = good.used_in_fit.to_numpy()
    res_el = (good.d_el_deg - good.model_d_el_deg) * 60
    res_e = (good.d_east_deg - good.model_d_east_deg) * 60

    # 1. offsets vs El and Az, data and model
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharey="row")
    for j, (x, xl) in enumerate((("req_el", "requested El [deg]"), ("req_az", "requested Az [deg]"))):
        for i, (y, ym, yl) in enumerate((("d_el_deg", "model_d_el_deg", "dEl [arcmin]"),
                                         ("d_east_deg", "model_d_east_deg", "dEast [arcmin]"))):
            ax = axs[i, j]
            for n in nights:
                g = good[good.night == n]
                ax.plot(g[x], g[y] * 60, "o", color=col[n], label=f"{n} measured", ms=5)
                ax.plot(g[x], g[ym] * 60, "x", color="k", ms=5, label="model" if n == nights[0] else None)
            ax.plot(good[x][~used], good[y][~used] * 60, "s", mfc="none", mec="orange", ms=10, label="clipped")
            ax.set_xlabel(xl)
            ax.set_ylabel(yl)
            ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=8)
    fig.suptitle("Pointing offset = camera centre - requested position (on the sky)")
    fig.tight_layout()
    save(fig, "01_offsets_vs_el_az.png")

    # 2. quiver maps: measured, model, residual
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.2), sharey=True)
    for ax, (t, u_, v_, sc) in zip(axs, (("measured", good.d_east_deg * 60, good.d_el_deg * 60, 1.0),
                                         ("model", good.model_d_east_deg * 60, good.model_d_el_deg * 60, 1.0),
                                         ("residual x5", res_e * 5, res_el * 5, 1.0))):
        for n in nights:
            k = (good.night == n).to_numpy()
            ax.quiver(good.req_az[k], good.req_el[k], u_[k], v_[k], color=col[n], angles="xy", scale_units="xy",
                      scale=sc, width=0.004, label=n)
        ax.set_title(f"{t}   (arrows: (dEast, dEl); 1 arcmin drawn as 1 deg of the axes)", fontsize=9)
        ax.set_xlabel("Az [deg]")
        ax.set_xlim(-10, 370)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("El [deg]")
    axs[0].legend()
    fig.tight_layout()
    save(fig, "02_offset_maps.png")

    # 3. residuals
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    bins = np.linspace(-max(3, np.abs(np.r_[res_el, res_e]).max()), max(3, np.abs(np.r_[res_el, res_e]).max()), 25)
    axs[0].hist(res_el[used], bins, alpha=0.6, label=f"dEl rms {np.sqrt(np.mean(res_el[used] ** 2)):.2f}'")
    axs[0].hist(res_e[used], bins, alpha=0.6, label=f"dEast rms {np.sqrt(np.mean(res_e[used] ** 2)):.2f}'")
    axs[0].set_xlabel("measured - model [arcmin]")
    axs[0].legend()
    for ax, (x, xl) in zip(axs[1:], (("req_el", "El [deg]"), ("hour_utc", "hour (UTC)"))):
        for n in nights:
            k = (good.night == n).to_numpy()
            ax.plot(good[x][k], res_el[k], "o", color=col[n], ms=4, label=f"{n} dEl")
            ax.plot(good[x][k], res_e[k], "^", color=col[n], mfc="none", ms=5, label=f"{n} dEast")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel(xl)
        ax.set_ylabel("residual [arcmin]")
        ax.grid(alpha=0.3)
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "03_residuals.png")

    # 4. model maps over the sky
    az = np.linspace(0, 360, 181)
    el = np.linspace(20, 88, 69)
    A, E = np.meshgrid(az, el)
    mel, mea = model(A, E)
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, z, t in zip(axs, (mel * 60, mea * 60), ("model dEl [arcmin]", "model dEast [arcmin]")):
        lim = min(np.nanmax(np.abs(z)), 60.0)
        cs = ax.pcolormesh(A, E, z, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
        ax.contour(A, E, z, levels=np.arange(-60, 61, 2), colors="k", linewidths=0.4)
        for n in nights:
            g = good[good.night == n]
            ax.plot(g.req_az, g.req_el, "o", mfc="none", mec=col[n], ms=5, label=n)
        fig.colorbar(cs, ax=ax)
        ax.set_title(t + "  (circles: calibration data; outside them it is an extrapolation)", fontsize=9)
        ax.set_xlabel("Az [deg]")
    axs[0].set_ylabel("El [deg]")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "04_model_maps.png")

    # 5. star position on the CCD relative to the centre
    cam = cfg["camera"]
    ppm = cam["mm_per_arcmin"] / cam["mm_per_pixel"]
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    for n in nights:
        g = good[good.night == n]
        ax.plot(g.dx_pix, g.dy_pix, "o", color=col[n], label=n)
    ve, vn = _axis_vectors(cam, 5 * ppm)
    for v, lab, c in ((ve, "+El (star - centre)", "orange"), (vn, "+East (star - centre)", "deepskyblue")):
        ax.annotate("", xy=tuple(v), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=c, lw=2))
        ax.text(*(1.2 * v), lab, color=c, ha="center", fontsize=9)
    ax.plot(0, 0, "+", color="lime", ms=15, mew=2)
    ax.set_xlabel("star x - centre x [CCD pix]")
    ax.set_ylabel("star y - centre y [CCD pix]")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(f"Star image on the CCD (row 0 at top). {ppm:.2f} px = 1 arcmin", fontsize=9)
    fig.tight_layout()
    save(fig, "05_star_on_ccd.png")

    # 6. camera centre, LED fit and tracking checks over each night
    fig, axs = plt.subplots(2, 2, figsize=(13, 7))
    for n in nights:
        g = allp[allp.night == n]
        t = g.hour_utc
        axs[0, 0].plot(t, g.center_x - np.nanmedian(g.center_x), "o-", color=col[n], ms=3, label=f"{n} x")
        axs[0, 0].plot(t, g.center_y - np.nanmedian(g.center_y), "s--", color=col[n], ms=3, label=f"{n} y")
        axs[0, 1].plot(t, g.led_rms_pix, "o", color=col[n], label=n)
        axs[1, 0].plot(t, g.enc_minus_req_el_arcmin, "o", color=col[n], ms=3, label=f"{n} El")
        axs[1, 0].plot(t, g.enc_minus_req_east_arcmin, "^", color=col[n], mfc="none", ms=4, label=f"{n} East")
        bad = g[g.status != "ok"]
        axs[1, 1].plot(bad.hour_utc, [s[:28] for s in bad.status], "x", color=col[n], label=n)
    axs[0, 0].set_ylabel("camera centre - median [CCD px]")
    axs[0, 1].set_ylabel("LED similarity-fit rms [px]")
    axs[1, 0].set_ylabel("encoder - requested [arcmin]")
    axs[1, 0].set_ylim(-5, 5)
    axs[1, 1].set_title("frames rejected, and why", fontsize=9)
    for ax in axs.ravel():
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        ax.set_xlabel("hour (UTC)")
    fig.tight_layout()
    save(fig, "06_camera_centre_led_tracking.png")

    # 7. comparison with Owen's tables (if given)
    refs = []
    for n, p in (ref_csv or {}).items():
        if p and os.path.exists(p):
            r = pd.read_csv(p)
            tcol = "Timestamp UTC" if "Timestamp UTC" in r else "Timestamp"
            r["time_utc"] = pd.to_datetime(r[tcol].astype(str).str.replace('"', "").str.strip(" ,"), utc=True)
            refs.append(r.assign(night=n))
    if refs:
        ref = pd.concat(refs, ignore_index=True)
        mm = pd.merge(allp, ref[["time_utc", "Offset El", "Offset Az"]], on="time_utc", how="inner")
        mm = mm[np.isfinite(mm.d_el_deg)]
        mm.to_csv(os.path.join(outdir, "comparison_with_owen_tables.csv"), index=False, float_format="%.5f")
        fig, axs = plt.subplots(1, 2, figsize=(12, 5.4))
        for ax, (a, b, lab) in zip(axs, (("Offset El", "d_el_deg", "El"), ("Offset Az", "d_east_deg", "East"))):
            for n in nights:
                k = mm.night == n
                ax.plot(mm[a][k] * 60, mm[b][k] * 60, "o", color=col[n], label=n)
            lim = np.nanmax(np.abs(np.r_[mm[a], mm[b]])) * 60 * 1.1
            ax.plot([-lim, lim], [-lim, lim], "k:", lw=1, label="same sign")
            ax.plot([-lim, lim], [lim, -lim], "k--", lw=1, label="opposite sign")
            d = mm[b] * 60 - (1 if lab == "El" else -1) * mm[a] * 60
            ax.set_title(f"d{lab}: this pipeline vs Owen's table\n"
                         f"this - ({'+' if lab == 'El' else '-'}Owen): median {np.nanmedian(d):+.2f}', "
                         f"robust scatter {1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d))):.2f}'  "
                         f"(n={int(np.isfinite(d).sum())})", fontsize=9)
            ax.set_xlabel(f"Owen 'Offset {'El' if lab == 'El' else 'Az'}' [arcmin]")
            ax.set_ylabel(f"this pipeline d{lab} [arcmin]")
            ax.set_aspect("equal")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        save(fig, "07_comparison_with_owen_tables.png")
    return files
