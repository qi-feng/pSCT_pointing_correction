#!/usr/bin/env python3
"""pSCT pointing calibration, one command:

    python run_calibration.py                 # uses config.yaml next to this file
    python run_calibration.py --config other.yaml --no-frame-plots

Reads every focal-plane .raw frame and the record_tracking log in each night folder listed in the
config, measures the star offset from the camera centre, writes the offset tables (CSV), fits the
pointing model (YAML) and makes the diagnostic plots. See README.md.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from psct_pointing import calibrate  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    p.add_argument("--no-frame-plots", action="store_true", help="skip the per-frame overlay images (faster)")
    p.add_argument("--model", choices=["spherical", "ctbend", "simple", "physical"], default=None,
                   help="pointing-model form (default: model: kind in the config, spherical)")
    p.add_argument("--l-max", type=int, default=None, help="spherical model: highest degree l (default 1)")
    p.add_argument("--model-file", default=None, help="write the model here instead of model_file in the config")
    a = p.parse_args()
    t0 = time.time()
    model = calibrate.run(a.config, per_image=False if a.no_frame_plots else None,
                          kind=a.model, l_max=a.l_max, model_file=a.model_file)
    print(f"done in {time.time() - t0:.0f} s. Pointing model: {model}")


if __name__ == "__main__":
    main()
