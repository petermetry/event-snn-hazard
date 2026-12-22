import json, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from nets import *
from data import *

OUT = os.path.join(here, "..", "results")
torch.set_num_threads(int(os.environ.get("THREADS", 2)))
T_ = torch.from_numpy
inp = dict(
    frame=lambda D, k: T_(D[1][k]),
    events=lambda D, k: T_(D[0][k].reshape(len(k), -1, PX, PX).astype(np.float32)),
    snn=lambda D, k: T_(D[0][k].astype(np.float32)),
)


def ap(p, y):
    """Average precision."""
    o = np.argsort(-p)
    t = np.cumsum(y[o])
    return float((t / np.arange(1, len(y) + 1))[y[o] > 0].mean()) if y.sum() else float("nan")


def predict(net, kind, D, bs=100, all_t=False):
    net.eval()
    P = []
    with torch.no_grad():
        for j in range(0, len(D[2]), bs):
            y = net(inp[kind](D, np.arange(j, min(j + bs, len(D[2])))))
            P.append((y[0] if all_t else y[0][:, -1]).numpy() if kind == "snn" else y.numpy())
    return np.concatenate(P)


def train(kind, D, V, epochs, seed=0, lr=2e-3, bs=64):
    torch.manual_seed(seed)
    r = np.random.default_rng(seed)
    net = SNN() if kind == "snn" else CNN(1 if kind == "frame" else 2 * BINS)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-3)
    n = len(D[2])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr * 1.5, epochs * (n // bs))
    w = torch.tensor(2.0)
    H = []
    best = (0, None)
    ck = f"{OUT}/{kind}_{seed}.ckpt"
    e0 = 0
    if os.path.exists(ck):
        c = torch.load(ck, weights_only=False)
        net.load_state_dict(c["net"])
        opt.load_state_dict(c["opt"])
        sch.load_state_dict(c["sch"])
        H, best, e0 = c["H"], c["best"], c["ep"] + 1
        r.bit_generator.state = c["rng"]  # an interrupted training goes on from its last epoch
    for ep in range(e0, epochs):
        net.train()
        for k in np.array_split(r.permutation(n)[: n // bs * bs], n // bs):
            k = np.sort(k)
            x = inp[kind](D, k)
            y = T_(D[2][k])
            q = r.integers(4)
            if q & 1:
                x, y = x.flip(-1), y.flip(-1)
            if q & 2:
                x, y = x.flip(-2), y.flip(-2)
            if kind == "snn":
                o, rate = net(x)
                l = (
                    sum(
                        c * nn.functional.binary_cross_entropy_with_logits(o[:, t], y, pos_weight=w)
                        for t, c in ((3, 0.15), (6, 0.25), (9, 0.6))
                    )
                    + 0.15 * torch.relu(rate.mean(1) - 0.08).sum()
                )
            else:
                l = nn.functional.binary_cross_entropy_with_logits(net(x), y, pos_weight=w)
            opt.zero_grad()
            l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sch.step()
        a = ap(predict(net, kind, V).ravel(), V[2].ravel())
        H.append(a)
        if a > best[0]:
            best = (a, {k: v.clone() for k, v in net.state_dict().items()})
        print(kind, seed, ep, round(a, 4), round(time.time() - t0), flush=True)
        torch.save(
            dict(
                net=net.state_dict(),
                opt=opt.state_dict(),
                sch=sch.state_dict(),
                H=H,
                best=best,
                ep=ep,
                rng=r.bit_generator.state,
            ),
            ck,
        )
    net.load_state_dict(best[1])
    torch.save(best[1], f"{OUT}/{kind}_{seed}.pt")
    os.remove(ck)
    return net, H


if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 2))) as ex:
        SC = list(ex.map(scene, [*range(160), *range(1000, 1030), *range(2000, 2050)], chunksize=8))
        print("scenes", round(time.time() - t0), flush=True)
    V = make(SC[160:190], 1000, 2)
    D, N = None, {}
    hf = f"{OUT}/history.json"
    H = json.load(open(hf)) if os.path.exists(hf) else {}
    for kind, s in [(k, s) for k in ("frame", "events") for s in range(3)] + [
        ("snn", 0)
    ]:  # trained networks are reused
        f = f"{OUT}/{kind}_{s}.pt"
        if os.path.exists(f):
            N[kind, s] = SNN() if kind == "snn" else CNN(1 if kind == "frame" else 2 * BINS)
            N[kind, s].load_state_dict(torch.load(f))
        else:
            D = D or make(SC[:160], 9000, 1)
            N[kind, s], H[f"{kind}_{s}"] = train(kind, D, V, 14, s)
            json.dump(H, open(hf, "w"))
    del D
    TS = SC[190:]
    ES, VS = (1.0, 1e-1, 1e-2, 1e-3, 3e-4, 1e-4, 3e-5), (20.0, 80.0, 200.0, 400.0)
    G = {}
    lat = {}
    th = {}
    Mc, Fo = fanout()
    en = {}
    vp = {k: 1 / (1 + np.exp(-predict(N[k, 0], k, V))) for k in ("frame", "events", "snn")}
    for k, p in vp.items():
        c = np.linspace(0.05, 0.95, 91)
        f = [2 * ((p > q) & (V[2] > 0)).sum() / ((p > q).sum() + V[2].sum()) for q in c]
        th[k] = float(c[int(np.argmax(f))])
    for i, E in enumerate(ES):
        for j, v in enumerate(VS):
            Q = make(TS, 300, 100 + 10 * i + j, E, v)
            g = {}
            for (k, s), net in N.items():
                p = predict(net, k, Q)
                g.setdefault(k, []).append(ap(p.ravel(), Q[2].ravel()))
            for k in ("frame", "events", "snn"):
                p = 1 / (1 + np.exp(-predict(N[k, 0], k, Q))) > th[k]
                y = Q[2] > 0
                g[k + "_rp"] = [
                    float((p & y).sum() / y.sum()),
                    float((p & y).sum() / max(p.sum(), 1)),
                ]
            pt = predict(N["snn", 0], "snn", Q, all_t=True)
            g["snn_t"] = [ap(pt[:, t].ravel(), Q[2].ravel()) for t in range(BINS)]
            g["texp_ms"] = float(Q[3][:, 2].mean() * 1e3)
            g["base"] = float(Q[2].mean())
            with torch.no_grad():
                _, rt = N["snn", 0](inp["snn"](Q, np.arange(100)))
            evs = float(Q[0].reshape(300, -1).sum(1).mean())
            ac = evs * Fo[0] + sum(
                float(rt[q].sum()) * CH[q] * (64 // (2, 4, 8, 8)[q]) ** 2 * Fo[q + 1]
                for q in range(4)
            )
            m1 = Mc[0] / 2 + sum(Mc[1:])
            m2 = Mc[0] * BINS + sum(Mc[1:])
            g["energy_uJ"] = dict(snn=ac * 0.9e-6, frame=m1 * 4.6e-6, events=m2 * 4.6e-6)
            g["events_px"] = evs / PX**2
            g["spike_rate"] = [float(x) for x in rt.mean(1)]
            G[f"{E:g}|{v:g}"] = g
            print(
                E,
                v,
                {k: np.round(g[k], 3).tolist() for k in ("frame", "events", "snn")},
                round(g["texp_ms"], 1),
                {k: round(x, 2) for k, x in g["energy_uJ"].items()},
                round(time.time() - t0),
                flush=True,
            )
    EXP = {}  # would a shorter exposure rescue the frame camera in fast motion?
    for i, E in enumerate(ES):
        for j, v in ((2, 200.0), (3, 400.0)):
            for tx in (0.010, 0.005, 0.0025):
                PAR[8] = tx
                Q = make(TS, 300, 100 + 10 * i + j, E, v)
                EXP.setdefault(f"{E:g}|{v:g}", {})[f"{tx * 1e3:g}"] = [
                    ap(predict(N["frame", s], "frame", Q).ravel(), Q[2].ravel()) for s in range(3)
                ]
            print(
                "exposure",
                E,
                v,
                {k: round(float(np.mean(x)), 3) for k, x in EXP[f"{E:g}|{v:g}"].items()},
                flush=True,
            )
    PAR[8] = 0.020
    r = np.random.default_rng(3)
    ex = []
    for E, v in ((1.0, 80.0), (1e-2, 400.0), (1e-3, 200.0), (1e-4, 200.0)):
        q = np.random.default_rng(17)
        s = [sample(TS[c], np.random.default_rng(c), E, v, 5) for c in (3,)][0]
        D1 = (s[0][None], s[1][None, None], s[2][None].astype(np.float32))
        ex.append(
            dict(
                E=E,
                v=v,
                ev=s[0],
                fr=s[1],
                y=s[2],
                texp=s[3],
                p={
                    k: 1 / (1 + np.exp(-predict(N[k, 0], k, D1)[0]))
                    for k in ("frame", "events", "snn")
                },
            )
        )
    json.dump(
        dict(
            grid=G,
            exposure=EXP,
            history=H,
            threshold=th,
            macs=Mc,
            fanout=Fo,
            params=sum(p.numel() for p in N["snn", 0].parameters()),
            n_train=9000,
            n_test=300,
        ),
        open(f"{OUT}/results.json", "w"),
    )
    pickle.dump(ex, open(f"{OUT}/example.pkl", "wb"))
    print("done", round(time.time() - t0))
