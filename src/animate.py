"""Fifty milliseconds in slow motion: the ground, both cameras and the spiking network.  Writes ../figures/slow_motion.gif."""

import sys, cv2, torch
from plotstyle import *
from data import *
from nets import *

OUT = os.path.join(here, "..", "results")
F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "figures")
FINE = 50  # one picture per millisecond
net = SNN()
net.load_state_dict(torch.load(f"{OUT}/snn_0.pt"))
net.eval()


def look(sc, r, E, speed, seed):
    """Like data.sample, with 1 ms bins and the moving view.  The event stream is the same, only sorted into finer bins."""
    I, hz = sc
    th, a, sc_ = r.uniform(0, 2 * np.pi), r.uniform(0, 2 * np.pi), r.uniform(0.8, 1.3)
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
    par = PAR.copy()
    par[2] = FINE
    ev, fr, te = (
        np.empty((FINE, 2, PX, PX), np.uint8),
        np.empty((PX, PX), np.float32),
        np.zeros(1, np.float32),
    )
    p = lambda x: x.ctypes.data_as(ctypes.c_void_p)
    LIB.sense(p(I), S, p(m), E, p(par), seed, p(ev), p(fr), p(te))
    u, v = np.meshgrid(np.arange(PX) - (PX - 1) / 2, np.arange(PX) - (PX - 1) / 2)
    W_ = []
    for k in range(FINE):
        t = (k + 1) * 0.001 - 0.050
        s, q = m[6] * (1 + m[7] * t), m[4] + m[5] * t
        cx = m[0] + (m[2] * np.cos(m[4]) - m[3] * np.sin(m[4])) * t * m[6]
        cy = m[1] + (m[2] * np.sin(m[4]) + m[3] * np.cos(m[4])) * t * m[6]
        x, y = cx + s * (np.cos(q) * u - np.sin(q) * v), cy + s * (np.sin(q) * u + np.cos(q) * v)
        W_.append(cv2.remap(I, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR))
    L = (
        map_coordinates(hz.astype(np.float32), [y, x], order=0).reshape(8, 8, 8, 8).mean((1, 3))
        > 0.08
    )
    with torch.no_grad():
        o, _ = net(torch.from_numpy(ev.reshape(BINS, 5, 2, PX, PX).sum(1).astype(np.float32))[None])
    return (
        W_,
        ev,
        (fr - fr.mean()) / (fr.std() + 1e-6),
        L,
        torch.sigmoid(o[0]).numpy(),
        float(te[0]),
    )


COND = ((1e-2, 200.0, "1 % of sunlight, 200 px/s"), (1e-4, 80.0, "0.01 % of sunlight, 80 px/s"))
SHOTS = 4
if __name__ == "__main__":
    SC = [scene(20003 + 7 * k) for k in range(SHOTS)]
    Z = [
        [look(SC[k], np.random.default_rng(40 + k), E, v, 900 + k) for k in range(SHOTS)]
        for E, v, _ in COND
    ]
    fig, ax = plt.subplots(2, 4, figsize=(8.0, 4.6), dpi=100)
    im, bx = [], []
    for i, (_, _, l) in enumerate(COND):
        q = [
            ax[i, 0].imshow(np.zeros((PX, PX)), cmap="gray", vmin=0.2, vmax=1.9),
            ax[i, 1].imshow(np.zeros((PX, PX)), cmap="gray", vmin=-2, vmax=3),
            ax[i, 2].imshow(np.zeros((PX, PX)), cmap="RdBu_r", vmin=-1.5, vmax=1.5),
            ax[i, 3].imshow(
                np.zeros((8, 8)), cmap="Blues", vmin=0, vmax=0.8, extent=(-0.5, 63.5, 63.5, -0.5)
            ),
        ]
        im.append(q)
        [noaxis(a) for a in ax[i]]
        ax[i, 0].set_ylabel(l, fontsize=8.5)
    for a, t in zip(
        ax[0], ("Ground (true)", "Frame camera", "Events, last 5 ms", "Spiking network")
    ):
        a.set_title(t)
    clock = fig.text(0.99, 0.012, "", ha="right", fontsize=9)
    fig.text(
        0.01,
        0.012,
        "Red boxes: cells with a hazard.  The frame is ready after 50 ms.",
        fontsize=8.5,
    )
    fig.get_layout_engine().set(rect=(0, 0.05, 1, 0.95))

    def draw(n):
        s, k = divmod(n, FINE + 12)
        k = min(k, FINE - 1)
        for i in range(2):
            W_, ev, fr, L, o, te = Z[i][s]
            im[i][0].set_data(W_[k])
            im[i][1].set_data(fr if k >= FINE - 1 else np.full((PX, PX), -2.0))
            e = ev[max(0, k - 4) : k + 1].astype(float).sum(0)
            im[i][2].set_data(e[0] - e[1])
            im[i][3].set_data(o[min(k // 5, 9)] if k >= 4 else np.zeros((8, 8)))
            if k == 0 or n == 0:
                [b.remove() for b in bx if b.axes in ax[i]]
                bx[:] = [b for b in bx if b.axes is not None and b.axes not in ax[i]]
                for a in (ax[i, 0], ax[i, 3]):
                    bx.extend(
                        a.add_patch(
                            plt.Rectangle(
                                (8 * c - 0.5, 8 * r - 0.5), 8, 8, fill=False, ec=C["red"], lw=0.9
                            )
                        )
                        for r, c in np.argwhere(L)
                    )
        clock.set_text(f"{k + 1} ms")

    print(
        "exposures [ms]",
        [round(1e3 * Z[i][0][5], 1) for i in range(2)],
        "events per pixel",
        [round(float(np.mean([z[1].sum() / PX**2 for z in Z[i]])), 2) for i in range(2)],
    )
    movie(f"{F}/slow_motion.gif", fig, draw, SHOTS * (FINE + 12), fps=15, colors=96, hold=0.5)
