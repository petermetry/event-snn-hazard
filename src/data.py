"""Training and test samples: 50 ms of flight over a patch of ground, seen by both cameras, with an 8 x 8 hazard map as the target."""

import ctypes, os, subprocess
from lunar import *

here = os.path.dirname(os.path.abspath(__file__))
so = os.path.join(here, "_sensor.so")
src = os.path.join(here, "sensor.c")
if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
    subprocess.check_call(
        ["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", src, "-o", so, "-lm"]
    )
LIB = ctypes.CDLL(so)
LIB.sense.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_float,
    ctypes.c_void_p,
    ctypes.c_uint64,
] + [ctypes.c_void_p] * 3
PX, BINS, S, RES = 64, 10, 420, 0.10
PAR = np.array([0.050, 100, BINS, 0.18, 0.03, 30000.0, 3000.0, 1.0, 0.020, 2e6, 6.0], np.float32)


def scene(seed):
    """Reflectance as seen from above (mean 1) and hazard mask: rocks higher than 0.25 m and slopes above 22 deg."""
    r = np.random.default_rng(seed)
    t = make_terrain(
        S,
        RES,
        seed,
        relief=0.35,
        dmin=1.0,
        dmax=12,
        density=r.uniform(0.08, 0.35),
        rock_k=r.uniform(0.02, 0.10),
        rock_dmin=0.35,
        rock_dmax=1.8,
    )
    s = sun_vector(r.uniform(0, 360), r.uniform(8, 50))
    ax = t.axis()
    X, Y = np.meshgrid(ax, ax)
    I = (
        shade(t, s, np.array([0, 0, 1.0]), X.ravel(), Y.ravel(), t.shadow(s)).reshape(S, S)
        + 0.02 * t.albedo
    )
    I = gaussian_filter(I, 0.6)
    hz = np.zeros((S, S), bool)
    for x, y, D, H in t.rocks:
        if H > 0.25:
            hz |= (X - x) ** 2 + (Y - y) ** 2 < (D / 2) ** 2
    return (I / I.mean()).astype(np.float32), hz | (t.slope_deg(0.5) > 22)


def sample(sc, r, E, speed, seed):
    """speed: image motion [px/s].  One output pixel is 0.1 m x scale."""
    I, hz = sc
    th = r.uniform(0, 2 * np.pi)
    a = r.uniform(0, 2 * np.pi)
    sc_ = r.uniform(0.8, 1.3)
    m = np.array(
        [
            *r.uniform(75, S - 75, 2),
            speed * np.cos(th),
            speed * np.sin(th),
            a,
            r.normal() * 0.12,
            sc_,
            r.normal() * 0.15,
        ],
        np.float32,
    )
    ev = np.empty((BINS, 2, PX, PX), np.uint8)
    fr = np.empty((PX, PX), np.float32)
    te = np.zeros(1, np.float32)
    p = lambda x: x.ctypes.data_as(ctypes.c_void_p)
    LIB.sense(p(I), S, p(m), E, p(PAR), seed, p(ev), p(fr), p(te))
    u, v = np.meshgrid(np.arange(PX) - (PX - 1) / 2, np.arange(PX) - (PX - 1) / 2)
    x, y = m[0] + sc_ * (np.cos(a) * u - np.sin(a) * v), m[1] + sc_ * (
        np.sin(a) * u + np.cos(a) * v
    )
    L = (
        map_coordinates(hz.astype(np.float32), [y, x], order=0).reshape(8, 8, 8, 8).mean((1, 3))
        > 0.08
    )
    s = fr.std() + 1e-6
    return ev, ((fr - fr.mean()) / s).astype(np.float32), L, float(te[0])


def make(scenes, n, seed, E=None, speed=None):
    r = np.random.default_rng(seed)
    ev, fr, L, C = (
        np.empty((n, BINS, 2, PX, PX), np.uint8),
        np.empty((n, 1, PX, PX), np.float32),
        np.empty((n, 8, 8), np.float32),
        np.empty((n, 3)),
    )
    for i in range(n):
        e = 10 ** r.uniform(-4.5, 0) if E is None else E
        v = np.exp(r.uniform(np.log(10), np.log(400))) if speed is None else speed
        ev[i], fr[i, 0], L[i], t = sample(
            scenes[r.integers(len(scenes))], r, e, v, int(r.integers(2**40))
        )
        C[i] = e, v, t
    return ev, fr, L, C
