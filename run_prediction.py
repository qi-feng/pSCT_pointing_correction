#!/usr/bin/env python3
"""Predict the pSCT camera-centre pointing and where sky objects land on the camera, using the
calibrated pointing model (output/pointing_model.yaml).

Telescope position, choose one:
  --log FILE [--use requested|encoder]     record_tracking log (or skycam log, requested only)
  --ra RA --dec DEC [--frame apparent|icrs] requested position (apparent of date, or J2000 catalogue)
  --az AZ --el EL --time T                  encoder position at one time (held fixed in RA/Dec)

Times (default: the whole log at --step):
  --start T --end T [--step SECONDS]   or   --times T1 T2 ...

Objects (ICRS/J2000): bright catalogue stars around the pointing (--maglim, --radius; --maglim 0 to skip)
plus any --object "NAME:RA,DEC".

Examples
  python run_prediction.py --log ../cobalt_tracking_data/record_tracking_042026.txt \
      --start "2026-04-21 05:15" --end "2026-04-21 05:30" --step 60 --object "Mrk 421:166.113808,38.208833"
  python run_prediction.py --ra 166.113808 --dec 38.208833 --frame icrs \
      --start "2026-04-21 05:15" --end "2026-04-21 05:30" --maglim 7
  python run_prediction.py --log ../cobalt_tracking_data/record_tracking_042026.txt --use encoder \
      --times "2026-04-21 05:20:00" "2026-04-21 05:20:30"
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from psct_pointing import analysis as A  # noqa: E402
from psct_pointing import common as C  # noqa: E402


def parse_object(s):
    name, rd = s.rsplit(":", 1)
    ra, dec = rd.split(",")
    return name.strip(), float(ra), float(dec)


def plot_tracks(pos, bore, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    for v in range(0, 121, 40):
        ax.axvline(v, color="0.8", lw=0.8)
        ax.axhline(v, color="0.8", lw=0.8)
    ax.plot(60, 60, "+", color="magenta", ms=14, mew=2)
    on = pos[pos.on_camera]
    for name, g in on.groupby("name", sort=False):
        g = g.sort_values("time_utc")
        mag = g.mag.iloc[0]
        ax.plot(g.x_pix, g.y_pix, "-", lw=1.2, color="tab:red" if np.isnan(mag) else "tab:blue")
        ax.plot(g.x_pix.iloc[-1], g.y_pix.iloc[-1], "o", ms=max(2.0, 9 - (0 if np.isnan(mag) else mag)),
                mfc="none", color="tab:red" if np.isnan(mag) else "tab:blue")
        if np.isnan(mag) or mag <= 6.5:
            ax.text(g.x_pix.iloc[-1] + 1.5, g.y_pix.iloc[-1] + 1.5,
                    name + ("" if np.isnan(mag) else f" {mag:.1f}"), fontsize=7)
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 120)
    ax.set_aspect("equal")
    ax.set_xlabel("pSCT camera x pixel  (+Az to the left)")
    ax.set_ylabel("pSCT camera y pixel  (+El down)")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None, help="pointing model YAML (default output/pointing_model.yaml)")
    p.add_argument("--log")
    p.add_argument("--use", choices=["requested", "encoder"], default="requested")
    p.add_argument("--ra", type=float)
    p.add_argument("--dec", type=float)
    p.add_argument("--frame", choices=["apparent", "icrs"], default="apparent")
    p.add_argument("--az", type=float)
    p.add_argument("--el", type=float)
    p.add_argument("--time")
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--step", type=float, default=60.0)
    p.add_argument("--times", nargs="+")
    p.add_argument("--object", action="append", default=[], type=parse_object)
    p.add_argument("--maglim", type=float, default=7.0)
    p.add_argument("--radius", type=float, default=5.0)
    p.add_argument("--max-gap", type=float, default=120.0, help="s; no prediction further than this from a log sample")
    p.add_argument("--out", default=os.path.join(HERE, "output", "prediction"))
    p.add_argument("--no-plot", action="store_true")
    a = p.parse_args()

    model = A.load_model(a.model)
    if a.log:
        trk = A.Track.from_log(a.log, use=a.use)
    elif a.ra is not None and a.dec is not None:
        trk = A.Track.from_radec(a.ra, a.dec, frame=a.frame)
    elif a.az is not None and a.el is not None and a.time:
        trk = A.Track.from_encoder([a.time], [a.az], [a.el])
    else:
        p.error("give --log, or --ra/--dec, or --az/--el/--time")

    if a.times:
        times = C.to_time(a.times)
    elif a.start and a.end:
        times = A.time_grid(a.start, a.end, a.step)
    elif a.log:
        times = A.time_grid(trk.t[0], trk.t[-1], a.step)
    elif a.time:
        times = C.to_time([a.time])
    else:
        p.error("give --times or --start/--end")

    bore = A.Track.boresight(trk, times, model, a.max_gap)
    ok = np.isfinite(bore.boresight_el.to_numpy())
    if not ok.any():
        sys.exit("no valid telescope position at the requested times (outside the log?)")
    bore, times = bore[ok].reset_index(drop=True), times[ok]

    objs = list(a.object)
    if a.maglim > 0:
        st = A.bright_stars(trk.radec_icrs(times[len(times) // 2]), a.radius, a.maglim)
        objs = A.objects_table(objs) if objs else None
        import pandas as pd
        objs = pd.concat([o for o in (objs, st) if o is not None], ignore_index=True)
    pos = A.camera_positions(times, bore, objs)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    bore.to_csv(a.out + "_boresight.csv", index=False, float_format="%.6f")
    pos.to_csv(a.out + "_objects.csv", index=False, float_format="%.5f")
    print(f"{len(bore)} times ({bore.time_utc.iloc[0]} .. {bore.time_utc.iloc[-1]}), input = {trk.source}")
    print(f"model offset: dEl {bore.d_el_arcmin.min():+.1f}..{bore.d_el_arcmin.max():+.1f}', "
          f"dEast {bore.d_east_arcmin.min():+.1f}..{bore.d_east_arcmin.max():+.1f}'")
    print(f"{pos[pos.on_camera].name.nunique()} objects on the camera at some time")
    print(f"wrote {a.out}_boresight.csv and {a.out}_objects.csv")
    if not a.no_plot:
        plot_tracks(pos, bore, a.out + "_camera.png",
                    f"{bore.time_utc.iloc[0]:%Y-%m-%d %H:%M:%S} - {bore.time_utc.iloc[-1]:%H:%M:%S} UTC, "
                    f"input: {trk.source}; circles = last time")
        print(f"wrote {a.out}_camera.png")


if __name__ == "__main__":
    main()
