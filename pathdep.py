"""Does the earlier walk matter? Path dependence in a frozen Qwen, step 1 of MemoryOfMemoryIndex.

    python pathdep.py                 the whole thing, one command; writes runs/<time>/
    python pathdep.py --quick         smaller, to see that it runs (a few minutes)
    python pathdep.py --tiny          a random tiny model, plumbing only, no download

The last k spots of a walk are written after block 8 into k slots of "Path: _ _ _ _ _ _", and Qwen answers one of
three questions: what is the LAST item on the path, what is the path ABOUT, what comes NEXT. What comes out is
the answer distribution (and the last slot's own state further up the model).

Measured, with the reference scale always in the same units:

  gate     Does the frame work at all? Written word states vs the same words as text: is the last word named?
  noise    The same input in a different batch. Everything below must be far above this.
  history  Same last spot, different earlier walks: how much the answer changes, compared with stepping the
           last spot to a NEIGHBOURING word (same history) and to a FAR word.
  order    The same earlier words in reversed or shuffled order, compared with different earlier words.
  lag      Replace one earlier slot with a far word: how much the answer changes, by how far back that slot is.
  predict  Held-out journeys (their last word never seen in training). Predict the answer from
             A  the last spot's decoded label (its nearest word)
             B  the last spot's full vector
             C  B plus the last move
             D  the whole walk
           and D with the earlier walk swapped for another journey's (does D use the history it is given),
           nearest-journey copies, and the training mean.
  latent   Across pairs of journeys: does distance in the space predict distance in the answers?

Nothing here is tuned to make history matter. It may come out that it barely does; that is an answer too.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import lm as L
import measure as M
from space import Space, unit

HERE = os.path.dirname(os.path.abspath(__file__))


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Run:
    def __init__(self, lm, space, a, folder):
        self.lm, self.sp, self.a, self.folder = lm, space, a, folder
        self.qs = a.questions
        self.rng = np.random.default_rng(a.seed)
        self.res = {}

    def raw(self, P):
        return self.sp.raw(P)

    def outs(self, V):
        """Run every question on V [n, k, d] (raw). -> {q: {"ans": ..., layer: ...}}"""
        return {q: self.lm.run(V, q, batch=self.a.batch) for q in self.qs}

    def endpoints(self, n):
        return self.rng.choice(len(self.sp.words), size=min(n, len(self.sp.words)), replace=False)

    def top(self, H, n=3):
        lp = self.lm.logprobs(H)
        v, ix = lp.topk(n, dim=-1)
        return [[(w, round(float(p), 3)) for w, p in zip(self.lm.words_of(i), np.exp(vv.cpu().numpy()))]
                for i, vv in zip(ix.cpu().numpy(), v)]

    # ------------------------------------------------------------------ gate
    def gate(self):
        a, sp, lm = self.a, self.sp, self.lm
        E = self.endpoints(a.endpoints)
        chains = [sp.into(self.rng, e, a.k, a.K) for e in E]
        last = [lm.first_token(sp.words[c[-1]]) for c in chains]
        first = [lm.first_token(sp.words[c[0]]) for c in chains]

        def ranks(H, tok):
            lp = lm.logprobs(H)
            t = lp[np.arange(len(tok)), tok][:, None]
            return (lp > t).sum(-1).cpu().numpy()
        plain = lm.run_plain([lm.plain_ids([sp.words[i] for i in c], "end") for c in chains], batch=a.batch)
        written = lm.run(self.raw(sp.spots(chains)), "end", batch=a.batch)["ans"]
        blank = np.repeat(self.raw(sp.blank)[None, None], a.k, 1)
        blank_out = lm.run(np.repeat(blank, len(chains), 0), "end", batch=a.batch)["ans"]
        out = {}
        for name, H in (("text", plain), ("written", written), ("all slots blank", blank_out)):
            rl, rf = ranks(H, last), ranks(H, first)
            out[name] = dict(last_hit1=float((rl == 0).mean()), last_hit10=float((rl < 10).mean()),
                             last_median_rank=float(np.median(rl)), first_hit10=float((rf < 10).mean()))
        out["example"] = dict(path=[sp.words[i] for i in chains[0]], text=self.top(plain[:1], 5)[0],
                              written=self.top(written[:1], 5)[0])
        self.res["gate"] = out
        g = out["written"]
        say(f"gate: last word named (top 10) - text {out['text']['last_hit10']:.2f}, written {g['last_hit10']:.2f}, "
            f"blank {out['all slots blank']['last_hit10']:.2f}")
        if g["last_hit10"] <= out["all slots blank"]["last_hit10"] + 0.05:
            say("WARNING: written walks are not read better than blank slots. The frame may not carry the walk; "
                "read the rest with that in mind.")

    # ------------------------------------------------------------------ history
    def history(self):
        a, sp = self.a, self.sp
        E = self.endpoints(a.endpoints)
        Mh, k = a.histories, a.k
        rows, plan = [], []
        for e in E:
            hs = [sp.into(self.rng, e, k, a.K)[:-1] for _ in range(Mh)]
            nb = sp.neighbours(e, 3)
            near, far = int(self.rng.choice(nb)), sp.far(self.rng, e)
            base = len(rows)
            for h in hs:
                rows.append(sp.spots(h + [e]))
            rows.append(np.concatenate([np.repeat(sp.blank[None], k - 1, 0), sp.spots([e])]))
            rows.append(sp.spots(hs[0] + [near]))
            rows.append(sp.spots(hs[0] + [far]))
            plan.append(dict(e=int(e), base=base, hs=hs, near=near, far=far))
        V = self.raw(np.stack(rows))
        say(f"history: {len(E)} endpoints x {Mh} histories ({len(V)} walks x {len(self.qs)} questions)")
        O = self.outs(V)
        self._noise(V[:min(48, len(V))], O)
        out, examples = {}, []
        iu = np.triu_indices(Mh, 1)
        for q in self.qs:
            H = O[q]["ans"]
            per = {n: [] for n in ("history", "blank", "near", "far")}
            lay = {l: {n: [] for n in ("history", "near", "far")} for l in self.lm.later}
            for p in plan:
                b = p["base"]
                hist = np.arange(b, b + Mh)
                A, B = hist[iu[0]], hist[iu[1]]
                per["history"].append(M.js(self.lm, H[A], H[B]).mean())
                per["blank"].append(M.js(self.lm, H[hist], np.repeat(H[b + Mh:b + Mh + 1], Mh, 0)).mean())
                per["near"].append(M.js(self.lm, H[b:b + 1], H[b + Mh + 1:b + Mh + 2])[0])
                per["far"].append(M.js(self.lm, H[b:b + 1], H[b + Mh + 2:b + Mh + 3])[0])
                for l in self.lm.later:
                    S = O[q][l]
                    lay[l]["history"].append(M.cosd(S[A], S[B]).mean())
                    lay[l]["near"].append(M.cosd(S[b], S[b + Mh + 1]))
                    lay[l]["far"].append(M.cosd(S[b], S[b + Mh + 2]))
            out[q] = dict(js={n: M.boot(v) for n, v in per.items()},
                          history_over_near=M.ratio_boot(per["history"], per["near"]),
                          history_over_far=M.ratio_boot(per["history"], per["far"]),
                          last_slot_state={str(l): dict({n: M.boot(v) for n, v in d.items()},
                                                        history_over_near=M.ratio_boot(d["history"], d["near"]))
                                           for l, d in lay.items()})
            r = out[q]["history_over_near"]
            say(f"  {q:6s} JS history {out[q]['js']['history']['mean']:.3g}  neighbour {out[q]['js']['near']['mean']:.3g}"
                f"  far {out[q]['js']['far']['mean']:.3g}   history/neighbour {r['ratio']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]")
        for p in plan[:4]:          # what it actually says: the same end, different walks
            b = p["base"]
            ex = dict(end=self.sp.words[p["e"]], walks=[])
            for j, h in enumerate(p["hs"][:4]):
                ex["walks"].append(dict(path=[self.sp.words[i] for i in h + [p["e"]]],
                                        **{q: self.top(O[q]["ans"][b + j:b + j + 1])[0] for q in self.qs}))
            examples.append(ex)
        out["examples"] = examples
        self.res["history"] = out

    def _noise(self, V, O):
        """The same walks in batches of another size: differences here are numerics, not meaning."""
        small = {q: self.lm.run(V, q, batch=7) for q in self.qs}
        n = len(V)
        self.res["noise"] = {q: dict(js_max=float(M.js(self.lm, O[q]["ans"][:n], small[q]["ans"]).max()),
                                     cos_max={str(l): float(M.cosd(O[q][l][:n], small[q][l]).max())
                                              for l in self.lm.later}) for q in self.qs}
        say("noise floor (JS max):", {q: f"{v['js_max']:.2e}" for q, v in self.res["noise"].items()})

    # ------------------------------------------------------------------ order
    def order(self):
        a, sp, k = self.a, self.sp, self.a.k
        E = self.endpoints(a.endpoints)
        rows = []
        for e in E:
            h = sp.into(self.rng, e, k, a.K)[:-1]
            h2 = sp.into(self.rng, e, k, a.K)[:-1]
            perm = list(self.rng.permutation(len(h)))
            while perm == list(range(len(h))) and len(h) > 1:
                perm = list(self.rng.permutation(len(h)))
            for hh in (h, h[::-1], [h[i] for i in perm], h2):
                rows.append(sp.spots(list(hh) + [int(e)]))
        V = self.raw(np.stack(rows))
        say(f"order: {len(E)} endpoints")
        O = self.outs(V)
        out = {}
        for q in self.qs:
            H = O[q]["ans"]
            i = np.arange(0, len(V), 4)
            rev, shuf, other = (M.js(self.lm, H[i], H[i + j]) for j in (1, 2, 3))
            out[q] = dict(js=dict(reversed=M.boot(rev), shuffled=M.boot(shuf), other_words=M.boot(other)),
                          reversed_over_other=M.ratio_boot(rev, other), shuffled_over_other=M.ratio_boot(shuf, other))
            say(f"  {q:6s} reversed/other words {out[q]['reversed_over_other']['ratio']:.2f}   "
                f"shuffled/other words {out[q]['shuffled_over_other']['ratio']:.2f}")
        self.res["order"] = out

    # ------------------------------------------------------------------ lag
    def lag(self):
        a, sp, k = self.a, self.sp, self.a.k
        E = self.endpoints(a.endpoints)
        rows = []
        for e in E:
            for _ in range(a.lag_reps):
                c = sp.into(self.rng, e, k, a.K)
                rows.append(sp.spots(c))
                for j in range(k):
                    m = list(c)
                    m[j] = sp.far(self.rng, int(e))
                    rows.append(sp.spots(m))
        V = self.raw(np.stack(rows))
        say(f"lag: {len(E)} endpoints x {a.lag_reps}")
        O = self.outs(V)
        out = {}
        step = k + 1
        base = np.arange(0, len(V), step)
        for q in self.qs:
            H = O[q]["ans"]
            curve = {}
            for j in range(k):
                d = M.js(self.lm, H[base], H[base + 1 + j])
                curve[str(k - 1 - j)] = M.boot(d)            # 0: the last spot itself, 1: the one before, ...
            lay = {}
            for l in self.lm.later:
                S = O[q][l]
                lay[str(l)] = {str(k - 1 - j): M.boot(M.cosd(S[base], S[base + 1 + j])) for j in range(k)}
            out[q] = dict(js_by_lag=curve, last_slot_cos_by_lag=lay)
            say(f"  {q:6s} JS by lag (0 = last spot): " +
                "  ".join(f"{g}:{curve[str(g)]['mean']:.3g}" for g in range(k)))
        self.res["lag"] = out

    # ------------------------------------------------------------------ predict + latent
    def predict(self):
        a, sp, k = self.a, self.sp, self.a.k
        n = a.journeys
        P = np.zeros((n, k, sp.C.shape[1]), np.float32)
        for i in range(n):
            P[i] = sp.continuous(self.rng, k, a.K)[0]
        label = sp.nearest(P[:, -1], 1)[:, 0]
        test = np.array([(int(lb) * 2654435761 % 2 ** 32) % 5 == 0 for lb in label])     # by label, not by row
        tr, te = np.where(~test)[0], np.where(test)[0]
        say(f"predict: {n} continuous journeys, {len(tr)} train / {len(te)} test (test last words never in training)")
        O = self.outs(self.raw(P))
        U = unit(P)
        feats = {"A label": sp.U[label], "B vector": U[:, -1],
                 "C vector+move": np.concatenate([U[:, -1], U[:, -1] - U[:, -2]], 1),
                 "D whole walk": U.reshape(n, -1)}
        sh = te[self.rng.permutation(len(te))]
        Dsh = U.copy()
        Dsh[te, :-1] = U[sh, :-1]                         # test endpoints keep their own last spot
        out = {}
        for q in self.qs:
            Y = O[q]["ans"]
            norm = float(np.linalg.norm(Y[tr], axis=1).mean())

            def score(Pred):
                Pred = Pred * (norm / np.maximum(np.linalg.norm(Pred, axis=1, keepdims=True), 1e-9))
                return dict(js=M.boot(M.js(self.lm, Pred.astype(np.float32), Y[te])), r2=M.r2(Y[te], Pred, Y[tr].mean(0)))
            res = {"mean of training": score(np.repeat(Y[tr].mean(0, keepdims=True), len(te), 0))}
            for name, F in feats.items():
                pred, alpha = M.ridge(F[tr], Y[tr], F[te], seed=a.seed)
                res[name] = dict(score(pred), alpha=alpha)
                if name.startswith("D"):
                    Dpred = M.ridge(F[tr], Y[tr], Dsh.reshape(n, -1)[te], seed=a.seed)[0]
                    res["D, history swapped at test"] = score(Dpred)
            res["nearest journey by B"] = score(M.nearest_copy(feats["B vector"][tr], Y[tr], feats["B vector"][te]))
            res["nearest journey by D"] = score(M.nearest_copy(feats["D whole walk"][tr], Y[tr], feats["D whole walk"][te]))
            out[q] = res
            say(f"  {q:6s} held-out JS: " + "  ".join(f"{nm.split()[0]}:{v['js']['mean']:.3g}" for nm, v in res.items()
                                                       if nm[:1] in "ABCD" and len(nm.split()[0]) == 1)
                + f"  D-swapped:{res['D, history swapped at test']['js']['mean']:.3g}"
                + f"  mean:{res['mean of training']['js']['mean']:.3g}")
        self.res["predict"] = out
        self.latent(P, U, label, O)
        np.savez_compressed(os.path.join(self.folder, "episodes.npz"), spots=P.astype(np.float16), label=label,
                            test=test, **{f"ans_{q}": O[q]["ans"].astype(np.float16) for q in self.qs})

    def latent(self, P, U, label, O, pairs=4000):
        n = len(P)
        i, j = self.rng.integers(0, n, pairs), self.rng.integers(0, n, pairs)
        keep = i != j
        i, j = i[keep], j[keep]
        lat_end = M.cosd(U[i, -1], U[j, -1])
        lat_path = M.cosd(U[i], U[j]).mean(1)
        same = np.where(label[i] == label[j])[0]
        out = {}
        for q in self.qs:
            d = M.js(self.lm, O[q]["ans"][i], O[q]["ans"][j])
            big = lat_end >= np.percentile(lat_end, 75)
            small_out = d <= np.percentile(d, 25)
            out[q] = dict(spearman_end=M.spearman(lat_end, d), spearman_path=M.spearman(lat_path, d),
                          big_move_small_change=float(small_out[big].mean()),    # 0.25 if unrelated
                          same_label_pairs=int(len(same)),
                          js_same_label=M.boot(d[same]) if len(same) else None, js_all=M.boot(d))
            say(f"  {q:6s} spearman(latent end, answer) {out[q]['spearman_end']:.2f}  (whole path) "
                f"{out[q]['spearman_path']:.2f}   big move but small change: {out[q]['big_move_small_change']:.2f}")
        self.res["latent"] = out


# ---------------------------------------------------------------------- report
def verdicts(res, qs):
    lines = []
    for q in qs:
        h = res.get("history", {}).get(q)
        if h:
            r = h["history_over_near"]
            lines.append(f"[{q}] same last spot, different earlier walk: the answer moves {r['ratio']:.2f}x as much as "
                         f"stepping the last spot to a neighbouring word [{r['lo']:.2f}, {r['hi']:.2f}].")
        o = res.get("order", {}).get(q)
        if o:
            lines.append(f"[{q}] reversing the earlier walk changes the answer {o['reversed_over_other']['ratio']:.2f}x as "
                         f"much as walking through other words.")
        p = res.get("predict", {}).get(q)
        if p:
            b, d, s = (p[x]["js"]["mean"] for x in ("B vector", "D whole walk", "D, history swapped at test"))
            a_ = p["A label"]["js"]["mean"]
            lines.append(f"[{q}] held-out prediction error (JS): label {a_:.3g}, vector {b:.3g}, whole walk {d:.3g}, "
                         f"whole walk with someone else's history {s:.3g}.")
    return lines


def plots(res, qs, folder, k):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    if "history" in res:
        names = ["history", "near", "far", "blank"]
        w = 0.8 / len(qs)
        for n_, q in enumerate(qs):
            v = [res["history"][q]["js"][nm]["mean"] for nm in names]
            ax[0].bar(np.arange(len(names)) + n_ * w, v, w, label=q)
        ax[0].set_xticks(np.arange(len(names)) + 0.4 - w / 2)
        ax[0].set_xticklabels(["other earlier walk", "last spot to neighbour", "last spot far", "earlier slots blank"],
                              rotation=15, fontsize=8)
        ax[0].set_ylabel("answer change (JS, nats)")
        ax[0].set_title("same last spot, different history")
        ax[0].legend()
    if "lag" in res:
        for q in qs:
            c = res["lag"][q]["js_by_lag"]
            ax[1].plot(range(k), [c[str(g)]["mean"] for g in range(k)], "o-", label=q)
        ax[1].set_xlabel("how far back the replaced slot is (0 = last spot)")
        ax[1].set_yscale("log")
        ax[1].set_title("how long the walk is remembered")
        ax[1].legend()
    if "predict" in res:
        names = ["mean of training", "A label", "B vector", "C vector+move", "D whole walk", "D, history swapped at test"]
        w = 0.8 / len(qs)
        for n_, q in enumerate(qs):
            ax[2].bar(np.arange(len(names)) + n_ * w, [res["predict"][q][nm]["js"]["mean"] for nm in names], w, label=q)
        ax[2].set_xticks(np.arange(len(names)) + 0.4 - w / 2)
        ax[2].set_xticklabels(["mean", "A label", "B vector", "C +move", "D walk", "D swapped"], rotation=15, fontsize=8)
        ax[2].set_ylabel("held-out answer error (JS)")
        ax[2].set_title("predicting the answer")
        ax[2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "pathdep.png"), dpi=130)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=L.MODEL)
    ap.add_argument("--revision", default=L.REVISION)
    ap.add_argument("--dtype", default="auto", choices=("auto", "float32", "bfloat16", "float16"))
    ap.add_argument("--k", type=int, default=6, help="slots: the last k spots of the walk")
    ap.add_argument("--endpoints", type=int, default=128)
    ap.add_argument("--histories", type=int, default=12, help="different earlier walks per endpoint")
    ap.add_argument("--lag-reps", type=int, default=4)
    ap.add_argument("--journeys", type=int, default=4000, help="continuous journeys for the predictors")
    ap.add_argument("--K", type=int, default=40, help="each next word is drawn from this many nearest")
    ap.add_argument("--questions", default="end,about,next")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="gate,history,order,lag,predict")
    ap.add_argument("--quick", action="store_true", help="small sizes, to see that it runs")
    ap.add_argument("--tiny", action="store_true", help="random tiny model: plumbing only")
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    a = ap.parse_args(argv)
    a.questions = [q for q in a.questions.split(",") if q in L.QUESTIONS]
    if a.quick or a.tiny:
        a.endpoints, a.histories, a.lag_reps, a.journeys = 24, 6, 2, 400
    began = time.time()
    if a.tiny:
        lm, limit = L.tiny(), 400
    else:
        say(f"loading {a.model} ...")
        lm, limit = L.load(a.model, a.revision, dtype=a.dtype), None
    folder = os.path.join(a.out, time.strftime("%Y%m%d-%H%M%S") + ("_tiny" if a.tiny else "_quick" if a.quick else ""))
    os.makedirs(folder, exist_ok=True)
    say(f"model {getattr(lm.model.config, '_name_or_path', 'tiny')}: {lm.n} blocks, walk written after block {lm.read}, "
        f"last slot read after blocks {lm.later}; writing to {folder}")
    ids, pos = lm.frame(a.k, a.questions[0])
    say(f"the frame (slots hold '{lm.neutral.strip()}' until the walk is written into them at positions {pos}):\n"
        + lm.tok.decode(ids))
    sp = Space(lm, limit=limit, cache_dir=a.out)
    run = Run(lm, sp, a, folder)
    run.res["settings"] = dict({k_: v for k_, v in vars(a).items()}, words=len(sp.words), blocks=lm.n, read=lm.read,
                               later=lm.later, dtype=str(lm.dtype), median_word_length=sp.m)
    steps = [s for s in a.only.split(",") if s]
    for s in steps:
        getattr(run, s)()
        with open(os.path.join(folder, "results.json"), "w", encoding="utf-8") as f:
            json.dump(run.res, f, indent=1, ensure_ascii=False)
    run.res["minutes"] = round((time.time() - began) / 60, 1)
    lines = verdicts(run.res, a.questions)
    with open(os.path.join(folder, "results.json"), "w", encoding="utf-8") as f:
        json.dump(run.res, f, indent=1, ensure_ascii=False)
    with open(os.path.join(folder, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    plots(run.res, a.questions, folder, a.k)
    say("done in", run.res["minutes"], "minutes")
    print("\n".join(lines))
    print(f"\nEverything is in {folder} (results.json, report.txt, pathdep.png, episodes.npz).")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
