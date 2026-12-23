"""How an event pixel and a spiking neuron work.  Writes ../figures/principle.png."""

from animate import *


def pixel(I, E, seed, dt=5e-4):
    """One pixel of sensor.c in Python: low-pass filter, memory, thresholds and noise events."""
    r = np.random.default_rng(seed)
    al = 1 - np.exp(-2 * np.pi * min(PAR[5] * E, PAR[6]) * dt)
    noise = PAR[7] * (1 + 3 * min(1, 1e-3 / E)) * dt
    L = np.log(I + 2e-6 / E + 1e-3)
    lp, mem, th = L[0], L[0], PAR[3]
    out, ev = [], []
    for k, l in enumerate(L):
        lp += al * (l - lp)
        while lp - mem > th:
            mem += th
            ev.append((k * dt, 1))
        while mem - lp > th:
            mem -= th
            ev.append((k * dt, -1))
        if r.random() < noise:
            ev.append((k * dt, 0))
        out.append((l, lp, mem))
    return np.array(out), ev


sc = scene(20003)
fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.6), height_ratios=(1, 1))
q = np.lib.stride_tricks.sliding_window_view(np.log(sc[0] + 0.02), 60, axis=1)[80:340:4, 60:300:4]
y0, x0 = np.unravel_index(
    (q.max(-1) - q.min(-1) + 0.4 * np.abs(np.diff(q, axis=-1)).sum(-1)).argmax(), q.shape[:2]
)  # a line that crosses a rock
row = sc[0][
    80 + 4 * y0, 60 + 4 * x0 : 120 + 4 * x0
]  # brightness along a line on the ground, seen by one pixel that moves over it
t = np.arange(0, 0.150, 5e-4)
I = np.interp(t * 400, np.arange(len(row)), row)
for a, E, tt in (
    (ax[0, 0], 1.0, "One pixel in full sunlight"),
    (ax[0, 1], 1e-4, "The same pixel at 0.01 % of sunlight"),
):
    o, ev = pixel(I, E, 3)
    a.plot(1e3 * t, o[:, 0], color=C["light"], lw=2.5, label="log brightness")
    a.plot(1e3 * t, o[:, 1], color="k", lw=1, label="what the pixel follows")
    a.step(1e3 * t, o[:, 2], color=C["blue"], lw=1, ls="--", label="level at the last event")
    y0 = o[:, 0].min() - 0.35
    for s, c in ((1, C["red"]), (-1, C["blue"]), (0, C["gold"])):
        q = [1e3 * x for x, z in ev if z == s]
        a.vlines(q, y0, y0 + 0.22, color=c, lw=1.3)
    a.set(xlabel="time [ms]", title=f"{tt}: {len(ev)} events", xlim=(0, 150))
    print(E, "events", len(ev), "of them noise", sum(z == 0 for _, z in ev))
ax[0, 0].set_ylabel("log brightness [-]")
ax[0, 0].text(1, ax[0, 0].get_ylim()[0] + 0.02, "")
h, l = ax[0, 0].get_legend_handles_labels()
h += [
    plt.Line2D([], [], color=C["red"], marker="|", ls="", ms=8, mew=1.5),
    plt.Line2D([], [], color=C["blue"], marker="|", ls="", ms=8, mew=1.5),
    plt.Line2D([], [], color=C["gold"], marker="|", ls="", ms=8, mew=1.5),
]
fig.legend(
    h,
    l + ["event: brighter", "event: darker", "event: noise"],
    loc="outside lower center",
    ncol=3,
    fontsize=7.5,
    columnspacing=1,
    handlelength=1.6,
)
# one real neuron of the first layer of the trained network while it receives events
W_, ev, fr, L, o, te = look(sc, np.random.default_rng(40), 1e-2, 200.0, 900)
x = torch.from_numpy(ev.reshape(BINS, 5, 2, PX, PX).sum(1).astype(np.float32))
with torch.no_grad():
    I = net.b[0](net.c[0](x))
    a_ = float(torch.sigmoid(net.leak[0]))
    v, V, S_ = torch.zeros_like(I[0]), [], []
    for k in range(BINS):
        v = a_ * v + I[k]
        V.append(v.clone())
        s = (v > net.th).float()
        S_.append(s)
        v = v - s * net.th
V, S_, I = torch.stack(V).numpy(), torch.stack(S_).numpy(), I.numpy()
c, i, j = np.argwhere((S_.sum(0) == 3) & (np.abs(V).max(0) < 3) & (V.min(0) > -1.2))[5]
tm = 5 * np.arange(1, BINS + 1)
b = ax[1, 0]
b.bar(tm, I[:, c, i, j], 1.6, color=C["light"], label="input")
xs, ys, u = [0], [0], 0.0
for k in range(BINS):  # leak between the bins, jump at each input, reset after a spike
    q = np.linspace(0, 1, 8)
    xs += list(5 * k + 5 * q)
    ys += list(u * a_**q)
    u = u * a_ + I[k, c, i, j]
    xs += [tm[k]]
    ys += [u]
    if u > net.th:
        b.plot(tm[k], u, "^", color=C["red"], ms=6, zorder=5)
        u -= net.th
        xs += [tm[k]]
        ys += [u]
b.plot(xs, ys, color=C["blue"], lw=1.4)
b.axhline(net.th, color="k", ls=":", lw=0.8)
b.text(51, net.th, "fires", va="center", fontsize=7.5)
b.set(
    xlabel="time [ms]",
    ylabel="membrane [-]",
    title=f"One neuron: {int(S_[:, c, i, j].sum())} spikes in 50 ms",
    xlim=(0, 57),
)
print("leak per 5 ms", round(a_, 2), "neuron", c, i, j)
b = ax[1, 1]
k = np.random.default_rng(0).choice(S_[0].size, 400, replace=False)
R_ = S_.reshape(BINS, -1)[:, k]
o = np.argsort(R_.sum(0))
y, x_ = np.nonzero(R_[:, o].T)
b.plot(tm[x_], y, "|", color=C["blue"], ms=1.6, mew=2.2)
b.set(
    xlabel="time [ms]",
    ylabel="neuron",
    title=f"400 neurons of the first layer: {100 * S_.mean():.0f} % fire per bin",
    xlim=(0, 57),
    ylim=(0, 400),
)
[letter(a, s) for a, s in zip(ax.flat, "abcd")]
fig.savefig(f"{F}/principle.png")
