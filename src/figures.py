import json, pickle
from plotstyle import *
from data import *

OUT, F = os.path.join(here, "..", "results"), os.path.join(here, "..", "figures")
R = json.load(open(f"{OUT}/results.json"))
X = pickle.load(open(f"{OUT}/example.pkl", "rb"))
G = R["grid"]
M = {
    "frame": (C["orange"], "s", "frame camera, CNN"),
    "events": (C["purple"], "^", "event camera, CNN"),
    "snn": (C["blue"], "o", "event camera, spiking network"),
}
ES = sorted({float(k.split("|")[0]) for k in G}, reverse=True)
VS = sorted({float(k.split("|")[1]) for k in G})
g = lambda E, v: G[f"{E:g}|{v:g}"]

fig, ax = plt.subplots(3, 4, figsize=(7.2, 5.5))
for j, x in enumerate(X):
    ax[0, j].imshow(x["fr"], cmap="gray", vmin=-2, vmax=3)
    ax[0, j].set_title(
        ("full" if x["E"] == 1 else f"{100 * x['E']:g} % of") + f" sunlight\n{x['v']:g} px/s"
    )
    a = x["ev"].astype(float).sum(0)
    ax[1, j].imshow(a[0] - a[1], cmap="gray", vmin=-3, vmax=3)
    ax[2, j].imshow(x["p"]["snn"], cmap="Blues", vmin=0, vmax=1, extent=(-0.5, 63.5, 63.5, -0.5))
    for a in ax[:, j]:
        noaxis(a)
        [
            a.add_patch(
                plt.Rectangle((8 * q - 0.5, 8 * p - 0.5), 8, 8, fill=False, ec=C["red"], lw=0.8)
            )
            for p, q in np.argwhere(x["y"])
        ]
for a, l in zip(ax[:, 0], ("frame", "events, 50 ms", "spiking network")):
    a.set_ylabel(l)
fig.savefig(f"{F}/example.png")
plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.1))
mean = lambda E, v, k: 100 * np.mean(g(E, v)[k])
for k, (c, mk, l) in M.items():
    for a, v in ((ax[0], 20.0), (ax[1], 400.0)):
        a.plot(
            ES, [mean(E, v, k) for E in ES], marker=mk, color=c, ls=LS[list(M).index(k)], label=l
        )
X_ = R["exposure"]
best = lambda E, v: 100 * max(
    [np.mean(g(E, v)["frame"])] + [np.mean(x) for x in X_.get(f"{E:g}|{v:g}", {}).values()]
)
ax[1].plot(
    ES,
    [best(E, 400.0) for E in ES],
    "s",
    ls=":",
    mfc="w",
    color=C["orange"],
    label="frame camera, best exposure",
)
b = 100 * np.mean([x["base"] for x in G.values()])
for a, t in ((ax[0], "Slow: 20 px/s"), (ax[1], "Fast: 400 px/s")):
    a.set(xscale="log", xlabel="light, fraction of full sunlight", title=t, ylim=(0, 72))
    a.invert_xaxis()
    a.axhline(b, color=C["light"], lw=0.8)
    a.text(1, b + 1, "chance", fontsize=7.5, color="#555")
ax[0].set_ylabel("average precision [%]")
for v, ls in zip((400.0, 20.0), ("-", "--")):
    ax[2].plot(
        np.arange(1, BINS + 1) * 5,
        100 * np.array(g(1e-2, v)["snn_t"]),
        color=C["blue"],
        ls=ls,
        marker="o",
        ms=3,
    )
    ax[2].text(
        50,
        100 * g(1e-2, v)["snn_t"][-1] + (3 if v < 100 else -10),
        f"{v:g} px/s",
        ha="right",
        fontsize=7.5,
        color=C["blue"],
    )
ax[2].set(
    xlabel="time since the first event [ms]", title="Spiking network, 1 % light", ylim=(0, 72)
)
fig.legend(*ax[1].get_legend_handles_labels(), loc="outside lower center", ncol=2)
[letter(a, s) for a, s in zip(ax, "abc")]
fig.savefig(f"{F}/results.png")
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
Y = [[mean(E, v, "events") - best(E, v) for E in ES] for v in VS]
im = ax[0].imshow(Y, cmap="RdBu", vmin=-30, vmax=30, aspect="auto")
for i in range(len(VS)):
    for j in range(len(ES)):
        ax[0].text(
            j,
            i,
            f"{Y[i][j]:+.0f}",
            ha="center",
            va="center",
            fontsize=8,
            color="w" if abs(Y[i][j]) > 19 else "k",
        )
ax[0].set(
    xticks=range(len(ES)),
    xticklabels=[f"{E:g}" for E in ES],
    yticks=range(len(VS)),
    yticklabels=[f"{v:g}" for v in VS],
    xlabel="light, fraction of full sunlight",
    ylabel="image motion [px/s]",
    title="Event camera minus frame camera [points]",
)
[s.set_visible(False) for s in ax[0].spines.values()]
for k, (c, mk, l) in M.items():
    e = [[g(E, v)["energy_uJ"][k] for v in VS] for E in ES]
    ax[1].plot(ES, np.mean(e, 1), marker=mk, color=c, ls=LS[list(M).index(k)])
    ax[1].text(
        ES[-1] * 0.8, np.mean(e, 1)[-1], {"frame": "", "events": "", "snn": ""}[k], fontsize=8
    )
ax[1].set(
    xscale="log",
    yscale="log",
    xlabel="light, fraction of full sunlight",
    ylabel="energy per decision [\u00b5J]",
    title="Energy, arithmetic only",
    ylim=(1, 60),
)
ax[1].invert_xaxis()
ax[1].legend(
    [plt.Line2D([], [], color=c, marker=mk, ls=LS[i]) for i, (c, mk, _) in enumerate(M.values())],
    [l for _, _, l in M.values()],
    loc="center left",
    fontsize=7.5,
)
[letter(a, s) for a, s in zip(ax, "ab")]
fig.savefig(f"{F}/map_energy.png")
