"""Analysis: given the calibrated pointing model, predict where the pSCT camera centre points and where
any sky position (catalogue stars, a source, ...) lands on the camera, at any time.

Inputs for the telescope position, whichever you have:
  * requested RA/Dec (apparent RA/Dec of date, as logged by the tracking system as current_RA/Dec,
    or catalogue J2000 RA/Dec with frame="icrs"), or
  * encoder El/Az (current_position_el/az in record_tracking).
Either can be a single value or a time series (e.g. a record_tracking or skycam log), and predictions
can be made at any times in or around it.

Python use:
    from psct_pointing import analysis as A
    model = A.load_model()                                   # output/pointing_model.yaml
    trk = A.Track.from_log("record_tracking_042026.txt")     # or Track.from_radec / Track.from_encoder
    times = A.time_grid("2026-04-21 05:15", "2026-04-21 05:30", step_s=30)
    bore = trk.boresight(times, model)                       # camera-centre az/el and apparent RA/Dec
    stars = A.bright_stars(trk.radec_icrs(times[0]), radius_deg=5, maglim=7)
    pos = A.camera_positions(times, bore, stars)             # one row per (time, object)
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import astropy.units as u
from astropy.coordinates import AltAz, SkyCoord, TETE

from . import common as C

DEFAULT_MODEL = os.path.join(C.ROOT_DIR, "output", "pointing_model.yaml")
STAR_CATALOG = os.path.join(C.ROOT_DIR, "data", "bright_stars_hyg_v8.csv")

# pSCT camera (as in the star movies): 120x120 pixel indices, centre (60, 60), 0.0692 deg per pixel,
# drawn with origin="lower": +Az to the LEFT, +El DOWN (the optics flip the image).
PSCT_CAMERA = dict(deg_per_pixel=0.0692, x0=60.0, y0=60.0, sx=-1.0, sy=-1.0, npix=120)
# Focal-plane mm, as in the csv_files *_positions_mrk421.csv / *_estimated_positions_mrk421.csv tables:
# x_mm toward +El (zenith), y_mm toward +Az, from the camera centre, 97.5 mm per degree.
PLATE_SCALE_MM_PER_DEG = 97.5


def load_model(path=None):
    path = path or DEFAULT_MODEL
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run run_calibration.py first, or pass the model file")
    return C.PointingModel.from_yaml(path)


def time_grid(start, end, step_s=60.0):
    t0, t1 = C.to_time(start), C.to_time(end)
    n = int(np.floor((t1 - t0).to_value(u.s) / step_s)) + 1
    return t0 + np.arange(n) * step_s * u.s


class Track:
    """Telescope position vs time, stored as apparent RA/Dec of date (smooth while tracking),
    so it can be interpolated to any time and turned into alt-az there."""

    def __init__(self, t, ra_app, dec_app, source):
        t = C.to_time(t)
        t = t if t.shape else t.reshape(1)
        o = np.argsort(t.unix)
        self.t, self.ra, self.dec, self.source = t[o], np.atleast_1d(ra_app)[o], np.atleast_1d(dec_app)[o], source

    # -- constructors
    @classmethod
    def from_radec(cls, ra_deg, dec_deg, t=None, frame="apparent"):
        """Requested position. frame="apparent" (tracking-system current_RA/Dec) or "icrs" (catalogue).
        With t=None the position is taken as fixed (valid at any time)."""
        if t is None:
            t = "2000-01-01"
            if frame == "icrs":
                return _FixedICRS(ra_deg, dec_deg)
        t = C.to_time(t)
        if frame == "icrs":
            ra_deg, dec_deg = C.icrs_to_apparent(ra_deg, dec_deg, t)
        return cls(t, ra_deg, dec_deg, "requested")

    @classmethod
    def from_encoder(cls, t, az_deg, el_deg):
        """Encoder alt-az samples -> apparent RA/Dec (unrefracted, same convention as the model)."""
        t = C.to_time(t)
        c = SkyCoord(az=np.asarray(az_deg) * u.deg, alt=np.asarray(el_deg) * u.deg,
                     frame=AltAz(obstime=t, location=C.SITE)).transform_to(TETE(obstime=t, location=C.SITE))
        return cls(t, c.ra.deg, c.dec.deg, "encoder")

    @classmethod
    def from_log(cls, path, use="requested", tracking_only=True):
        """record_tracking log (current_RA/Dec, current_position_az/el) or skycam log (trackingRA/Dec)."""
        head = open(path, errors="ignore").readline()
        if "current_RA" in head:
            d = C.load_record_tracking(path)
            if tracking_only:
                d = d[d.tracking]
            if use == "encoder":
                return cls.from_encoder(d.t, d.enc_az.to_numpy(), d.enc_el.to_numpy())
            return cls(d.t, d.ra.to_numpy(), d.dec.to_numpy(), "requested")
        if "trackingRA" in head:
            if use == "encoder":
                raise ValueError(f"{path} is a skycam log: it has no encoder positions")
            d = pd.read_csv(path).dropna(subset=["trackingRA", "trackingDec"])
            t = pd.to_datetime(d.Timestamp, format="%Y-%m-%d_%H:%M:%S.%f", utc=True, errors="coerce")
            ok = t.notna().to_numpy()
            return cls(t[ok], d.trackingRA.to_numpy()[ok], d.trackingDec.to_numpy()[ok], "requested")
        raise ValueError(f"{path}: not a record_tracking or skycam log")

    # -- evaluation
    def radec_app(self, times, max_gap_s=120.0):
        """Apparent RA/Dec of the requested/encoder position at `times` (linear interpolation;
        NaN further than max_gap_s from any sample unless the track is a single fixed point)."""
        times = C.to_time(times)
        tt = np.atleast_1d(times.unix)
        if len(self.t) == 1:
            return np.full(tt.shape, self.ra[0]), np.full(tt.shape, self.dec[0])
        ts = self.t.unix
        ra = np.rad2deg(np.unwrap(np.deg2rad(self.ra)))
        r = np.interp(tt, ts, ra) % 360
        d = np.interp(tt, ts, self.dec)
        i = np.clip(np.searchsorted(ts, tt), 1, len(ts) - 1)
        gap = np.minimum(np.abs(tt - ts[i - 1]), np.abs(tt - ts[i]))
        bad = (gap > max_gap_s) | (tt < ts[0] - max_gap_s) | (tt > ts[-1] + max_gap_s)
        r[bad], d[bad] = np.nan, np.nan
        return r, d

    def radec_icrs(self, t):
        r, d = self.radec_app(t)
        c = SkyCoord(np.atleast_1d(r) * u.deg, np.atleast_1d(d) * u.deg,
                     frame=TETE(obstime=C.to_time(t), location=C.SITE)).icrs
        return float(c.ra.deg[0]), float(c.dec.deg[0])

    def boresight(self, times, model, max_gap_s=120.0):
        """-> DataFrame: time, requested (or encoder) az/el, model offset, camera-centre az/el."""
        times = C.to_time(times)
        times = times if times.shape else times.reshape(1)
        r, d = self.radec_app(times, max_gap_s)
        az, el = C.apparent_radec_to_altaz(r, d, times)
        d_el, d_east = model(az, el)
        baz, bel = model.boresight(az, el)
        return pd.DataFrame({"time_utc": pd.to_datetime(times.unix, unit="s", utc=True).round("ms"),
                             "input": self.source, "ra_app": r, "dec_app": d, "az": az, "el": el,
                             "d_el_arcmin": d_el * 60, "d_east_arcmin": d_east * 60,
                             "boresight_az": baz % 360, "boresight_el": bel})


class _FixedICRS(Track):
    """A catalogue position held fixed: converted to apparent RA/Dec at each requested time."""

    def __init__(self, ra_deg, dec_deg):
        self.ra_icrs, self.dec_icrs, self.source = float(ra_deg), float(dec_deg), "requested"

    def radec_app(self, times, max_gap_s=None):
        times = C.to_time(times)
        r, d = C.icrs_to_apparent(np.full(np.atleast_1d(times.unix).shape, self.ra_icrs),
                                  np.full(np.atleast_1d(times.unix).shape, self.dec_icrs),
                                  times if times.shape else times.reshape(1))
        return np.atleast_1d(r), np.atleast_1d(d)

    def radec_icrs(self, t):
        return self.ra_icrs, self.dec_icrs


# ------------------------------------------------------------------ objects on the camera
def bright_stars(center_radec_icrs, radius_deg=5.0, maglim=7.0, catalog=STAR_CATALOG):
    """Catalogue stars (HYG v4.2, J2000) within radius of a centre -> DataFrame name, ra, dec, mag."""
    s = pd.read_csv(catalog)
    s = s[s.mag <= maglim]
    c = SkyCoord(*center_radec_icrs, unit="deg")
    sep = c.separation(SkyCoord(s.ra_deg.to_numpy() * u.deg, s.dec_deg.to_numpy() * u.deg)).deg
    s = s[sep <= radius_deg].rename(columns={"ra_deg": "ra", "dec_deg": "dec"})
    return s.sort_values("mag").reset_index(drop=True)


def objects_table(objects):
    """[('Mrk 421', 166.1138, 38.2088), ...] or a DataFrame with name, ra, dec (ICRS deg)."""
    if isinstance(objects, pd.DataFrame):
        return objects
    return pd.DataFrame([dict(name=o[0], ra=float(o[1]), dec=float(o[2]), mag=np.nan) for o in objects])


def camera_positions(times, bore, objects, camera=PSCT_CAMERA):
    """For each time and object: offsets from the camera centre on the sky (deg) and pSCT pixel coordinates.

    xi  : toward increasing Az (deg), eta: toward the zenith (deg)
    x_mm, y_mm: focal-plane mm from the camera centre (x toward +El, y toward +Az; csv_files convention)
    x_pix, y_pix: pSCT camera pixel coordinates (60, 60 = centre) in the movie display convention
    """
    objs = objects_table(objects)
    times = C.to_time(times)
    times = times if times.shape else times.reshape(1)
    az, el = C.icrs_to_altaz(objs.ra.to_numpy()[:, None], objs.dec.to_numpy()[:, None], times[None, :])
    xi, eta = C.tangent_offsets(az, el, bore.boresight_az.to_numpy()[None, :], bore.boresight_el.to_numpy()[None, :])
    s = camera["deg_per_pixel"]
    x = camera["x0"] + camera["sx"] * xi / s
    y = camera["y0"] + camera["sy"] * eta / s
    n_o, n_t = xi.shape
    out = pd.DataFrame({
        "time_utc": np.tile(bore.time_utc.to_numpy(), n_o),
        "name": np.repeat(objs.name.to_numpy(), n_t),
        "mag": np.repeat(objs.get("mag", pd.Series(np.nan, index=objs.index)).to_numpy(), n_t),
        "ra": np.repeat(objs.ra.to_numpy(), n_t), "dec": np.repeat(objs.dec.to_numpy(), n_t),
        "az": az.ravel(), "el": el.ravel(), "xi_deg": xi.ravel(), "eta_deg": eta.ravel(),
        "x_mm": eta.ravel() * PLATE_SCALE_MM_PER_DEG, "y_mm": xi.ravel() * PLATE_SCALE_MM_PER_DEG,
        "x_pix": x.ravel(), "y_pix": y.ravel(),
    })
    out["on_camera"] = out.x_pix.between(0, camera["npix"]) & out.y_pix.between(0, camera["npix"])
    return out
