#!/usr/bin/env python
"""Blind cross-check: predict star positions on the pSCT camera for every star-matched run and
overlay them on the movie frames (GIF per run).

Prediction = pointing model (output/pointing_model.yaml) + requested RA/Dec from the tracking logs
(cobalt_tracking_data: record_tracking preferred, skycam otherwise) + frame timestamps.
csv_files supplies only the movie frames and their timestamps.

    python run_overlay.py                  # all runs
    python run_overlay.py 400215 400243    # selected runs
"""
import argparse
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from psct_pointing import overlay  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="run numbers (default: every runX_star_matched folder)")
    p.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    p.add_argument("--model", default=None, help="pointing model YAML (default: model_file in the config)")
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    o = cfg.get("overlay", {})
    rel = lambda x: x if os.path.isabs(x) else os.path.normpath(os.path.join(HERE, x))
    model = rel(a.model or cfg.get("model_file", "output/pointing_model.yaml"))
    s = overlay.run(rel(o.get("movies_dir", "../csv_files")), rel(o.get("tracking_dir", "../cobalt_tracking_data")),
                    rel(o.get("output_dir", "../overlay_gifs")), model_file=model, runs=a.runs or None,
                    maglim=o.get("maglim", 7.5), radius_deg=o.get("radius_deg", 6.5),
                    max_gap_s=o.get("max_gap_s", 120), fps=o.get("fps", 2))
    if len(s):
        print(s.to_string(index=False))


if __name__ == "__main__":
    main()
