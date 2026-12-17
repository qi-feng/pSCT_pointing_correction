"""Shared pieces: site, time handling, coordinate frames, the pointing-model basis and its YAML file.

Sign convention used everywhere in this package
-----------------------------------------------
    d = (camera centre on the sky)  -  (requested position),   in degrees on the sky

    d_el   : elevation component (+ = camera centre is higher than requested)
    d_east : on-sky component along increasing azimuth (+ = camera centre is at larger Az)
    d_az   = d_east / cos(el)   (the same shift expressed as an azimuth-angle change)

so that

    boresight_el = el + d_el
    boresight_az = az + d_east / cos(el)

where (el, az) is the apparent, unrefracted alt-az of the requested RA/Dec at that time
(equivalently the encoder position, which matches it to ~0.5').
"""
from __future__ import annotations

import datetime as dt
import os
import warnings

import numpy as np
import pandas as pd
import yaml

import astropy.units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord, TETE
from astropy.time import Time
from astropy.utils import iers

warnings.filterwarnings("ignore", module="astropy")
warnings.filterwarnings("ignore", message=".*dubious year.*")
iers.conf.auto_download = False          # work offline; astropy-iers-data ships the tables

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(PKG_DIR)

# Fred Lawrence Whipple Observatory, pSCT
SITE = EarthLocation(lat=31.674997676 * u.deg, lon=-110.9521311 * u.deg, height=1268 * u.m)

BASIS_NAMES = ["1", "sinA", "cosA", "sin2A", "cos2A", "E*sinA", "E*cosA", "E", "E^2"]


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path, base=ROOT_DIR):
    """Paths in config files are relative to the pSCT_pointing_correction folder."""
    path = os.path.expanduser(str(path))
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(base, path))


# ------------------------------------------------------------------ time
def to_time(t):
    """Anything time-like (str, datetime, pandas, numpy, astropy) -> astropy Time (UTC).
    Naive strings/datetimes are taken as UTC."""
    if isinstance(t, Time):
        return t
    ts = pd.to_datetime(pd.Series(np.atleast_1d(t)), utc=True)
    out = Time(ts.dt.tz_convert(None).to_numpy().astype("datetime64[ns]"), scale="utc")
    return out if np.ndim(t) else out[0]


# ------------------------------------------------------------------ coordinates
def apparent_radec_to_altaz(ra_deg, dec_deg, t):
    """Requested RA/Dec as logged by the tracking system (apparent RA/Dec of date, astropy TETE)
    -> unrefracted (az, el) in degrees."""
    t = to_time(t)
    c = SkyCoord(np.asarray(ra_deg) * u.deg, np.asarray(dec_deg) * u.deg, frame=TETE(obstime=t, location=SITE))
    aa = c.transform_to(AltAz(obstime=t, location=SITE))
    return aa.az.deg, aa.alt.deg


def icrs_to_altaz(ra_deg, dec_deg, t):
    """Catalogue (J2000/ICRS) RA/Dec -> unrefracted (az, el). Broadcasts ra/dec against t."""
    t = to_time(t)
    c = SkyCoord(np.asarray(ra_deg) * u.deg, np.asarray(dec_deg) * u.deg, frame="icrs")
    aa = c.transform_to(AltAz(obstime=t, location=SITE))
    return aa.az.deg, aa.alt.deg


def icrs_to_apparent(ra_deg, dec_deg, t):
    """Catalogue RA/Dec -> apparent RA/Dec of date (what the tracking system would log)."""
    t = to_time(t)
    c = SkyCoord(np.asarray(ra_deg) * u.deg, np.asarray(dec_deg) * u.deg, frame="icrs")
    a = c.transform_to(TETE(obstime=t, location=SITE))
    return a.ra.deg, a.dec.deg


def tangent_offsets(az, el, az0, el0):
    """Exact gnomonic offsets (deg) of (az, el) about the centre (az0, el0).
    xi: toward increasing Az (on-sky "east" in this package), eta: toward the zenith."""
    a0, a = np.deg2rad(el0), np.deg2rad(el)
    daz = np.deg2rad((np.asarray(az) - np.asarray(az0) + 180.0) % 360.0 - 180.0)
    cosc = np.cos(a0) * np.cos(a) * np.cos(daz) + np.sin(a0) * np.sin(a)
    xi = np.cos(a) * np.sin(daz) / cosc
    eta = (np.cos(a0) * np.sin(a) - np.sin(a0) * np.cos(a) * np.cos(daz)) / cosc
    return np.rad2deg(xi), np.rad2deg(eta)


# ------------------------------------------------------------------ pointing model
# Three linear model forms (choose with model: kind in config.yaml):
#
#   spherical (default) -- spherical-harmonic model of Karl & Feng (after Mu et al. 2024), with the
#       elevation E as the polar angle and the azimuth A as the azimuthal angle, l = 0 .. l_max:
#           d_east * sin(E) = sum_k a_k Y_k(E, A)          (first block of coefficients)
#           d_el            = sum_k a_k Y_k(E, A)          (second block)
#       Y_k: for each l: P_l^0(cos E), then for m = 1..l: -P_l^m(cos E) sin(mA), P_l^m(cos E) cos(mA)
#       (P_l^m without the Condon-Shortley phase). l_max = 1 gives the 8-parameter model of the paper,
#           d_east sin E = a0 + a1 cos E - a2 sin E sin A + a3 sin E cos A
#           d_el         = a4 + a5 cos E - a6 sin E sin A + a7 sin E cos A
#       l_max = 2 gives 18 parameters.
#   ctbend -- CTBend (Spengler 2021) physically motivated form (shared c3, c4 between the two axes):
#           d_east = c0 + c2 tan E - c3 sin A tan E - c4 cos A tan E + c6 cos A + c7 sin A
#           d_el   = c1 + c3 cos A - c4 sin A + c5 cos E
#   simple -- 9 terms per axis, fitted separately: 1, sinA, cosA, sin2A, cos2A, E sinA, E cosA, E, E^2
#       (E, A in radians; the earlier default, as in Owen's scripts).
MODEL_KINDS = ("spherical", "ctbend", "simple")
_ALIASES = {"spherical_harmonics": "spherical", "physical": "ctbend", "empirical9": "simple", "empirical": "simple"}


def model_kind(kind):
    k = _ALIASES.get(str(kind).lower(), str(kind).lower())
    if k not in MODEL_KINDS:
        raise ValueError(f"unknown model kind {kind!r}; choose one of {MODEL_KINDS}")
    return k
BASIS_NAMES = ["1", "sinA", "cosA", "sin2A", "cos2A", "E*sinA", "E*cosA", "E", "E^2"]


def basis(el_deg, az_deg):
    """simple-model basis (per axis)."""
    E = np.deg2rad(np.asarray(el_deg, float))
    A = np.deg2rad(np.asarray(az_deg, float))
    E, A = np.broadcast_arrays(E, A)
    return np.stack([np.ones_like(E), np.sin(A), np.cos(A), np.sin(2 * A), np.cos(2 * A),
                     E * np.sin(A), E * np.cos(A), E, E ** 2], axis=-1)


def _sph_terms(E, A, l_max):
    from scipy.special import lpmv
    x = np.cos(E)
    cols, names = [], []
    for l in range(l_max + 1):
        cols.append(lpmv(0, l, x)); names.append(f"P{l}0(cosE)")
        for m in range(1, l + 1):
            P = (-1) ** m * lpmv(m, l, x)           # drop the Condon-Shortley phase
            cols.append(-P * np.sin(m * A)); names.append(f"-P{l}{m}(cosE)*sin{m if m > 1 else ''}A")
            cols.append(P * np.cos(m * A)); names.append(f"P{l}{m}(cosE)*cos{m if m > 1 else ''}A")
    return np.stack(cols, axis=-1), names


def design(kind, az_deg, el_deg, l_max=1):
    """-> (X_el, X_east, names): d_el = X_el @ p, d_east = X_east @ p for the parameter vector p."""
    kind = model_kind(kind)
    E = np.deg2rad(np.asarray(el_deg, float))
    A = np.deg2rad(np.asarray(az_deg, float))
    E, A = np.broadcast_arrays(E, A)
    z = np.zeros_like(E)
    if kind == "spherical":
        Y, nm = _sph_terms(E, A, l_max)
        k = Y.shape[-1]
        Z = np.zeros_like(Y)
        X_east = np.concatenate([Y / np.sin(E)[..., None], Z], axis=-1)
        X_el = np.concatenate([Z, Y], axis=-1)
        names = [f"a{i}: d_east*sinE <- {n}" for i, n in enumerate(nm)] + \
                [f"a{i + k}: d_el <- {n}" for i, n in enumerate(nm)]
        return X_el, X_east, names
    if kind == "ctbend":
        t, sA, cA = np.tan(E), np.sin(A), np.cos(A)
        X_east = np.stack([np.ones_like(E), z, t, -sA * t, -cA * t, z, cA, sA], axis=-1)
        X_el = np.stack([z, np.ones_like(E), z, cA, -sA, np.cos(E), z, z], axis=-1)
        names = ["c0: d_east const", "c1: d_el const", "c2: d_east tanE", "c3: -sinA tanE (east), cosA (el)",
                 "c4: -cosA tanE (east), -sinA (el)", "c5: d_el cosE", "c6: d_east cosA", "c7: d_east sinA"]
        return X_el, X_east, names
    if kind == "simple":
        B = basis(el_deg, az_deg)
        Z = np.zeros_like(B)
        return (np.concatenate([B, Z], axis=-1), np.concatenate([Z, B], axis=-1),
                [f"d_el <- {n}" for n in BASIS_NAMES] + [f"d_east <- {n}" for n in BASIS_NAMES])
    raise ValueError(f"unknown model kind {kind!r}; choose one of {MODEL_KINDS}")


class PointingModel:
    """d(az, el) = (d_el, d_east) in degrees; see the sign convention at the top of this file."""

    def __init__(self, kind, coef, l_max=1, meta=None):
        self.kind, self.l_max = model_kind(kind), int(l_max)
        self.coef = np.asarray(coef, float)
        self.meta = meta or {}
        self.names = design(kind, 45.0, 45.0, self.l_max)[2]

    def __call__(self, az_deg, el_deg):
        X_el, X_east, _ = design(self.kind, az_deg, el_deg, self.l_max)
        return X_el @ self.coef, X_east @ self.coef

    def boresight(self, az_deg, el_deg):
        """Requested (or encoder) az/el -> where the camera centre actually points."""
        d_el, d_east = self(az_deg, el_deg)
        el = np.asarray(el_deg, float)
        return np.asarray(az_deg, float) + d_east / np.cos(np.deg2rad(el)), el + d_el

    @staticmethod
    def _solve(kind, l_max, el, az, d_el, d_east, use):
        X_el, X_east, _ = design(kind, az[use], el[use], l_max)
        X = np.concatenate([X_el, X_east])
        y = np.concatenate([d_el[use], d_east[use]])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        return coef, X, y

    @classmethod
    def fit(cls, el, az, d_el, d_east, kind="spherical", l_max=1, clip_sigma=4.0, max_iter=5):
        """Least squares on the stacked (d_el, d_east) rows, iteratively dropping frames whose residual
        is more than clip_sigma (combined over the two axes). Sets .used, .coef_err, .loo_rms_arcmin."""
        el, az, d_el, d_east = (np.asarray(v, float) for v in (el, az, d_el, d_east))
        use = np.ones(len(el), bool)
        for _ in range(max_iter):
            coef, _, _ = cls._solve(kind, l_max, el, az, d_el, d_east, use)
            m = cls(kind, coef, l_max)
            pe, pn = m(az, el)
            re, rn = d_el - pe, d_east - pn
            r = np.hypot(re / np.std(re[use]), rn / np.std(rn[use]))
            new = r < clip_sigma * np.sqrt(2) if clip_sigma else use
            if np.array_equal(new, use):
                break
            use = new
        coef, X, y = cls._solve(kind, l_max, el, az, d_el, d_east, use)
        m = cls(kind, coef, l_max)
        m.used = use
        dof = max(len(y) - len(coef), 1)
        s2 = np.sum((y - X @ coef) ** 2) / dof
        m.coef_err = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
        # leave-one-frame-out prediction error: how well the model predicts a frame it has not seen
        idx = np.flatnonzero(use)
        le, ln = [], []
        for i in idx:
            u2 = use.copy(); u2[i] = False
            c2, _, _ = cls._solve(kind, l_max, el, az, d_el, d_east, u2)
            pe, pn = cls(kind, c2, l_max)(az[i], el[i])
            le.append(d_el[i] - pe); ln.append(d_east[i] - pn)
        m.loo_rms_arcmin = (float(np.sqrt(np.mean(np.square(le))) * 60), float(np.sqrt(np.mean(np.square(ln))) * 60))
        return m

    def to_yaml(self, path, meta):
        doc = {
            "model": self.kind,
            "l_max": self.l_max if self.kind == "spherical" else None,
            "convention": (
                "d = camera centre (boresight) minus requested position, on the sky, degrees. "
                "boresight_el = el + d_el; boresight_az = az + d_east / cos(el). "
                "(el, az): apparent, unrefracted alt-az of the requested RA/Dec "
                "(the tracking system logs apparent RA/Dec of date), or the encoder position. "
                "Model forms: see psct_pointing/common.py (E = elevation, A = azimuth)."
            ),
            "parameters": self.names,
            "coefficients_deg": [float(c) for c in self.coef],
        }
        if getattr(self, "coef_err", None) is not None:
            doc["coefficient_errors_deg"] = [float(c) for c in self.coef_err]
        doc.update(meta)
        with open(path, "w") as f:
            yaml.safe_dump(doc, f, sort_keys=False, width=110)

    @classmethod
    def from_yaml(cls, path):
        doc = load_yaml(path)
        kind = doc.get("model")
        if kind in MODEL_KINDS or kind in _ALIASES:
            return cls(kind, doc["coefficients_deg"], doc.get("l_max") or 1, meta=doc)
        if doc.get("basis", {}).get("names") == BASIS_NAMES:      # files written before the model options
            c = doc["coefficients_deg"]
            return cls("simple", list(c["d_el"]) + list(c["d_east"]), meta=doc)
        raise ValueError(f"{path}: unknown pointing-model format")


# ------------------------------------------------------------------ tracking logs
def find_record_tracking(folder):
    """record_tracking-style CSV(s) in a folder (any name): header has current_RA and current_tracking_error_t."""
    out = []
    for name in sorted(os.listdir(folder)):
        p = os.path.join(folder, name)
        if not os.path.isfile(p) or name.lower().endswith((".raw", ".png", ".jpg", ".pdf")):
            continue
        try:
            with open(p, errors="ignore") as f:
                head = f.readline()
        except OSError:
            continue
        if "current_RA" in head and "current_tracking_error_t" in head:
            out.append(p)
    return out


def load_record_tracking(paths):
    """-> DataFrame with t (UTC), ra/dec (requested, apparent of date), enc_az/enc_el, tracking flag."""
    if isinstance(paths, str):
        paths = [paths]
    dfs = []
    for p in paths:
        d = pd.read_csv(p)
        t = pd.to_datetime(d["current_tracking_error_t"], unit="ms", utc=True)
        tracking = d["is_tracking"].astype(str).str.lower().eq("true")
        dfs.append(pd.DataFrame({"t": t, "ra": d["current_RA"], "dec": d["current_Dec"],
                                 "enc_az": d["current_position_az"], "enc_el": d["current_position_el"],
                                 "tracking": tracking, "file": os.path.basename(p)}))
    return pd.concat(dfs, ignore_index=True).sort_values("t").reset_index(drop=True)


def local_time_from_filename(name, local_to_utc_hours=7.0):
    """'...-2026-05-25-20:52:54.raw' (Arizona local time, no DST) -> UTC pandas Timestamp."""
    import re
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})-(\d{2}):(\d{2}):(\d{2})", name)
    if not m:
        return None
    local = dt.datetime(*map(int, m.groups()))
    return pd.Timestamp(local + dt.timedelta(hours=local_to_utc_hours), tz="UTC")
