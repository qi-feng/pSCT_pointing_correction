# pSCT pointing correction

Two parts:

1. **Calibration** (`run_calibration.py`, or double-click `run_calibration.command`): reads the
   focal-plane CCD frames (`*.raw`) and the `record_tracking` log of each pointing night, measures how far
   the tracked star's image is from the camera centre, writes the offset tables, fits the pointing model
   to `output/pointing_model.yaml`, and makes all diagnostic plots.
2. **Analysis** (`run_prediction.py`, or `psct_pointing.analysis` from Python): with that model, predicts
   for any times where the camera centre points and where any RA/Dec (bright catalogue stars, a source)
   lands on the pSCT camera. The telescope position can come from the requested RA/Dec or from the encoder El/Az.

The image measurement reproduces Owen's pipeline (`owen_focal_plane_scripts/`, an unchanged copy of
`owen_plots/focal_plane_scripts`, used with `focal_plane_refactor` + `focal_plane_overlay`), but in one
place, without those two packages and with the sign fix described below.

```mermaid
flowchart TB
  subgraph CAL["Calibration (once): run_calibration.py"]
    direction TB
    C1["Inputs<br/>focal-plane CCD .raw frames + record_tracking"] --> C2["Measure each frame<br/>LEDs → camera centre; star centroid"]
    C2 --> C3["Offset per frame<br/>star − centre in pixels → (dEl, dEast)"]
    C1 -. "requested RA/Dec + time → Az, El;<br/>is_tracking" .-> C4
    C3 --> C4["Fit pointing model vs Az, El<br/>spherical (default) | ctbend | simple"]
    C4 --> M[("output/pointing_model.yaml")]
  end
  subgraph PRED["Prediction (any run): run_prediction.py / run_overlay.py"]
    direction TB
    P1["Inputs<br/>time + requested RA/Dec (or encoder El, Az)"] --> P2["Requested Az, El<br/>apparent RA/Dec → Alt-Az"]
    P2 --> P3["Camera centre<br/>requested Az, El + model offset"]
    P3 --> P4["Project stars and sources<br/>catalogue or any RA/Dec"]
    P4 --> P5["Predicted positions<br/>x_mm, y_mm, pixels, GIF overlays"]
  end
  M --> P3
```

## Quick start

```bash
pip install -r requirements.txt          # numpy scipy pandas matplotlib astropy pyyaml (+ sep, optional)
python run_calibration.py                # ~2 min for the two nights; --no-frame-plots for ~1.5 min
```

Edit `config.yaml` to add nights (`nights:` list: a label and a folder holding the `.raw` frames and the
tracking log; any file name for the log, it is recognised by its columns).

```bash
# camera centre and bright stars for a stretch of an April night, from the tracking log
python run_prediction.py --log ../cobalt_tracking_data/record_tracking_042026.txt \
    --start "2026-04-20 05:38" --end "2026-04-20 06:07" --step 60 \
    --object "Mrk 421:166.113808,38.208833"
# same from the encoder positions in that log
python run_prediction.py --log ../cobalt_tracking_data/record_tracking_042026.txt --use encoder \
    --start "2026-04-20 05:38" --end "2026-04-20 06:07"
# from a requested catalogue position only (no log needed)
python run_prediction.py --ra 166.113808 --dec 38.208833 --frame icrs \
    --start "2026-04-20 05:38" --end "2026-04-20 06:07" --maglim 7
```

Each prediction writes `<out>_boresight.csv` (requested/encoder az-el, model offset, camera-centre
az-el per time), `<out>_objects.csv` (per time and object: on-sky offset from the camera centre and pSCT
pixel x, y) and `<out>_camera.png`.

### Blind cross-check on the April star movies

```bash
python run_overlay.py                    # every run in ../csv_files (or: python run_overlay.py 400215 400243)
```

The prediction uses only the model, the requested RA/Dec in `../cobalt_tracking_data` (record_tracking
where it covers the run, skycam otherwise) and the timestamps. From `../csv_files` it reads only the movie
frames (`runX_image_frames.npy`) and the timestamps (`runX_center_offsets.csv`). Output in `../overlay_gifs/`:

* `runX_predicted.gif`: predicted Mrk 421 (cyan) and stars to V 7.5 (yellow) over the frames
  (+Az to the left, +El down, as the frames are displayed).
* `predictions/runX_predicted_positions_mrk421.csv`: same layout as csv_files'
  `runX_estimated_positions_mrk421.csv` (`name, x_mm_predicted, y_mm_predicted, time_abs, time_utc`, plus
  pixel and sky columns), at every timestamp of the run. x_mm is toward +El and y_mm toward +Az from the
  camera centre, at 97.5 mm/deg, as in csv_files.
* `predictions/runX_predicted_positions_all.csv`: the same for Mrk 421 and all the stars.
* `predictions/runX_predicted_boresight.csv` and `summary.csv`.

## Outputs of the calibration (`output/`)

| file | content |
|---|---|
| `pointing_offsets_May.csv`, `..._June.csv`, `..._all.csv` | one row per frame, with `status` (`ok` or why it was rejected) |
| `pointing_offsets_fit.csv` | the good frames with the model values and `used_in_fit` |
| `pointing_model.yaml` | coefficients, sign convention, fit statistics, rejected frames |
| `frames_<night>.pdf`, `frames/<night>/*.png` | every frame: LEDs, camera centre, selected star, offset, sky directions |
| `diagnostics/01..07_*.png` | offsets vs El/Az, offset maps, residuals, model maps, star on the CCD, camera centre / LED fit / tracking checks, comparison with Owen's tables |

Main columns of the offset tables:

* `req_el`, `req_az`: alt-az of the requested position (the tracked star) at the frame time
* `d_el_deg`, `d_east_deg`: **pointing offset = camera centre − requested position**, on the sky
* `d_az_deg = d_east_deg / cos(req_el)`; `boresight_el`, `boresight_az`: where the camera centre pointed
* `dx_pix`, `dy_pix`: star − camera centre on the CCD; `center_x/y`, `n_leds`, `led_rms_pix`: LED fit
* `enc_el`, `enc_az`: encoder; `enc_minus_req_*`: encoder − requested (≈ 0: the drive applies no model)
* `owen_dEl_arcmin`, `owen_dEast_arcmin`: the same frame in Owen's convention, for comparison

## Conventions

* **Pointing offset** `d = camera centre − requested position` on the sky. The model gives
  `boresight_el = el + d_el`, `boresight_az = az + d_east / cos(el)` with (el, az) the apparent,
  unrefracted alt-az of the requested RA/Dec, or the encoder position (they agree to ~0.5′).
* The tracking system logs **apparent RA/Dec of date** (`current_RA/Dec`, skycam `trackingRA/Dec`),
  not J2000. Reading them as J2000 is wrong by ~0.3° in 2026.
* Times: raw file names are Arizona local time (UTC−7); record_tracking times are taken from
  `current_tracking_error_t` (ms since 1970, UTC).
* Focal-plane CCD orientation (`camera.el_axis`, `camera.east_axis` in `config.yaml`): +El on the sky
  is along **+x** of the CCD image and +East (+Az) along **−y** (row 0 at the top).

### The sign fix relative to Owen's tables

Owen's overlay (`sky_offset_to_pixel`) assumed +El along −x. With that, his `Offset El` is right as a
pointing offset (camera centre − star) but his `Offset Az` (an on-sky East offset) has the opposite sign.
`diagnostics/07_comparison_with_owen_tables.png` shows it frame by frame: d_el = +Owen, d_east = −Owen.

How this was established: the April pSCT star movies (`../csv_files/run*_star_matched`) were predicted
blind from requested RA/Dec + time + model and compared with the stars in the movies. The camera centre
sits ~14′ *below* the requested position (gravity droop, growing toward low El), and the East
component only fits with the opposite sign. With this pipeline's model, the blind prediction of
those movies is good to about +1′ in El and +2′ in East (0.25 and 0.5 pSCT pixels).

### Differences from Owen's numbers besides the sign

* Camera centre: this uses the current `mirror_center` + `offset` of Owen's `overlay_config.yml`
  ("determined with square"). Owen's May table was made with a centre ~7 CCD px (~2′) different along
  East, so `d_east` differs from −Owen by about +2′ (see plot 07).
* LED fit: LEDs more than 3 px off the similarity fit are dropped (Owen's cv2 RANSAC does the same);
  Owen's code paired reference and found LEDs by position in the list, which breaks if one is missing.
* The star is still the largest-area source within ±80 CCD px of the centre. A satellite trail through
  the centre can beat the star (May 21:43:28 local); such frames are caught by the outlier rejection in the
  fit and listed under `clipped_images` in the YAML.

### Source detection

With `sep` installed (`pip install sep`) background and detection are exactly Owen's
(`focal_plane_refactor`, method `sep`) and the run is ~8x faster. Without it, a numpy/scipy version
is used; on the May + June frames it accepts the same 110 frames and agrees with `sep` to 0.13′ (El) and
0.08′ (East) rms.

## Model

Choose the form with `model: kind` in `config.yaml` or `python run_calibration.py --model <kind>`
(E = elevation, A = azimuth; d_east is the on-sky East offset, as measured on the focal plane). All are linear
least-squares fits with iterative 4σ clipping. The forms follow Karl & Feng, *Pointing Correction for the
prototype Schwarzschild-Couder Telescope*.

* **`spherical`** (default): spherical harmonics up to degree `l_max` (default 1), with E as the polar angle
  (after Mu et al. 2024). For `l_max: 1` (8 parameters):

  d_east · sin E = a0 + a1 cos E − a2 sin E sin A + a3 sin E cos A<br/>
  d_el = a4 + a5 cos E − a6 sin E sin A + a7 sin E cos A

  `l_max: 2` adds the quadrupole terms (18 parameters).
* **`ctbend`**: CTBend (Spengler 2021), physically motivated, 8 parameters with c3, c4 shared:

  d_east = c0 + c2 tan E − c3 sin A tan E − c4 cos A tan E + c6 cos A + c7 sin A<br/>
  d_el = c1 + c3 cos A − c4 sin A + c5 cos E
* **`simple`**: 9 terms per component, `1, sinA, cosA, sin2A, cos2A, E sinA, E cosA, E, E²` (A, E in radians),
  18 parameters (Owen's scripts).

Fits to the May + June data (110 good frames of 116, 109 used). The leave-one-out column predicts each frame
from a fit without it. The April column compares the blind Mrk 421 prediction with its measured position in
the csv_files movies (frame-weighted mean of per-run medians; 6.5 mm = 1 pSCT pixel):

| model | parameters | rms dEl / dEast | leave-one-out | April movies, x (El) / y (Az) |
|---|---|---|---|---|
| spherical, l_max 1 (default) | 8 | 0.68′ / 0.52′ | 0.70′ / 0.55′ | −2.6 / −0.2 mm |
| spherical, l_max 2 | 18 | 0.51′ / 0.27′ | 0.58′ / 0.30′ | −2.4 / −0.4 mm |
| ctbend | 8 | 2.89′ / 1.25′ | 2.97′ / 1.42′ | +1.1 / −1.3 mm |
| simple | 18 | 0.48′ / 0.26′ | 0.54′ / 0.29′ | −2.5 / −0.3 mm |

The YAML stores the model form, parameter names, coefficients and their errors, the fit statistics and the
El/Az range of the data (`fit.range_deg`). Outside that range (circles in `diagnostics/04_model_maps.png`)
every model is an extrapolation; `ctbend` has tan E terms that grow toward the zenith.

## Files

```
config.yaml                 inputs, camera geometry, options
run_calibration.py/.command calibration entry points
run_prediction.py           analysis entry point
run_overlay.py              blind cross-check: predictions + GIFs for the csv_files star movies
psct_pointing/common.py     site, time, frames, model forms, fit and YAML
psct_pointing/focal_plane.py   frame measurement (LEDs, centre, star, offset)
psct_pointing/calibrate.py  per-night processing, tables, fit
psct_pointing/plots.py      diagnostics
psct_pointing/analysis.py   prediction API
psct_pointing/overlay.py    movie overlay
data/bright_stars_hyg_v8.csv   stars to V = 8 from the HYG database v4.2 (CC BY-SA 4.0, astronexus.com)
owen_focal_plane_scripts/   Owen's original scripts, for reference
```

## Acknowledgements

Built on Owen's focal-plane pointing scripts and Qi Feng's `focal_plane_refactor` / `focal_plane_overlay`.
Code written with the help of Claude (Anthropic).
