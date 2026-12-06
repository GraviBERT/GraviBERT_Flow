"""
Fetch / load GWOSC strain files and GWTC PE releases (cached under
$REAL_EVENTS_DIR/cache/, see _common.py).  urllib + h5py only.

    from real_events import _common, fetch
    s = fetch.load_strain("GW150914_095045", "H1")   # dict: x, t0, dt, dq, inj, ...
    p = fetch.pe_path("GW150914_095045")              # local path of the PE .h5
"""
from __future__ import annotations

import os
import urllib.request

import h5py
import numpy as np

from real_events._common import CACHE_DIR, FS, load_manifest


def _event(name: str) -> dict:
    for ev in load_manifest()["events"]:
        if ev["name"] == name or ev["common"] == name:
            return ev
    raise KeyError(f"event {name!r} not in events.json")


def _download(url: str, dest: str) -> str:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        return dest
    tmp = dest + ".part"
    print(f"[fetch] downloading {url} -> {dest}")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)
    return dest


def strain_path(name: str, ifo: str) -> str:
    ev = _event(name)
    dest = os.path.join(CACHE_DIR, f"{ev['name']}_{ifo}.hdf5")
    return _download(ev["strain"][ifo]["url"], dest)


def pe_path(name: str) -> str:
    ev = _event(name)
    return _download(ev["pe_url"], os.path.join(CACHE_DIR, ev["pe_file"]))


def load_strain(name: str, ifo: str) -> dict:
    """
    Returns {'x': float64 strain, 't0': GPS start, 'dt', 'n', 'dq': (mask array, bits dict) or None,
             'inj': (mask array, bits dict) or None, 'path'}.  Asserts 4096 Hz.
    """
    path = strain_path(name, ifo)
    with h5py.File(path, "r") as f:
        g = f["strain"]["Strain"]
        x = g[()].astype(np.float64)
        t0 = float(g.attrs["Xstart"])
        dt = float(g.attrs["Xspacing"])
        out = {"x": x, "t0": t0, "dt": dt, "n": len(x), "path": path}
        for key, tag in (("DQmask", "dq"), ("Injmask", "inj")):
            grp = "quality/simple" if key == "DQmask" else "quality/injections"
            try:
                m = f[grp][key][()]
                bits_key = "DQShortnames" if key == "DQmask" else "InjShortnames"
                bits = [b.decode() if isinstance(b, bytes) else str(b) for b in f[grp][bits_key][()]]
                out[tag] = (m, {b: i for i, b in enumerate(bits)})
            except KeyError:
                out[tag] = None
    if abs(dt - 1.0 / FS) > 1e-12:
        raise ValueError(f"{path}: sample spacing {dt} != 1/{FS}")
    return out


def quality_ok(s: dict, t_lo: float, t_hi: float, require=("DATA", "CBC_CAT1", "CBC_CAT2", "CBC_CAT3")) -> dict:
    """Check DQ bits (1 Hz masks) over [t_lo, t_hi]; returns per-flag booleans (+ 'no_injection')."""
    res = {}
    i0, i1 = int(np.floor(t_lo - s["t0"])), int(np.ceil(t_hi - s["t0"]))
    if s.get("dq") is not None:
        m, bits = s["dq"]
        seg = m[max(i0, 0):i1]
        for flag in require:
            if flag in bits:
                res[flag] = bool(np.all((seg >> bits[flag]) & 1))
    if s.get("inj") is not None:
        m, bits = s["inj"]
        seg = m[max(i0, 0):i1]
        # injection bits are 1 when NO injection of that type is present (GWOSC convention)
        res["no_injection"] = bool(np.all(seg == m.max())) if len(seg) else True
        res["_inj_bits"] = bits
    return res
