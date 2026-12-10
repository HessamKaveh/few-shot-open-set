"""Part 2: teaching a robot real objects. Does "I don't know" survive a new place, and do foundation models fix it?

    python src/robot_study.py embed      # CORe50 frames -> cache/core50_{encoder}.npz (~10 min)
    python src/robot_study.py analyze    # results/robot/robot.json, figures, teachable/thresholds/*.json

CORe50 (Lomonaco & Maltoni, 2017): 50 hand-held household objects in 10 categories (5 objects each: plug adapters,
phones, scissors, light bulbs, cans, glasses, balls, markers, cups, remote controls), filmed in 11 sessions with
different backgrounds and lighting (8 indoor, 3 outdoor). Every 10th frame is used: 30 frames per object and session.

Open-set episode: 5 taught objects with K frames each from one teaching session (indoor), 10 query frames per taught
object and 10 frames of each of 5 untaught objects, all from the query session:
  same      the teaching session (frames not used for teaching)
  indoor    another indoor session (new background / lighting / hand)
  outdoor   an outdoor session
  2-session K frames split over two indoor sessions, queried in a third indoor session
Unknowns are "near" if they share a category with a taught object (someone else's cup), "far" otherwise.

Objects are split by category into two folds of 5 categories. Thresholds are calibrated on one fold (conformal lower
quantile of taught-query scores, alpha = 0.05) and tested on the other, then the folds swap.
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from teachable.memory import conformal_lower, object_scores  # noqa: E402

CORE50 = os.environ.get("CORE50_DIR", os.path.expanduser("~/datasets/core50/core50_128x128"))
CACHE, OUT = os.path.join(ROOT, "cache"), os.path.join(ROOT, "results", "robot")
TH_DIR = os.path.join(ROOT, "teachable", "thresholds")
ENCODERS = {"resnet12_cifar": "ResNet-12 (part 1, CIFAR)", "dinov2_vits14": "DINOv2 ViT-S/14",
            "dinov2_vitb14": "DINOv2 ViT-B/14", "clip_vitb16": "CLIP ViT-B/16"}
INDOOR, OUTDOOR = [1, 2, 4, 5, 6, 8, 9, 11], [3, 7, 10]
CATEGORIES = ["plug adapter", "mobile phone", "scissors", "light bulb", "can", "glasses", "ball", "marker", "cup",
              "remote control"]
SHOTS, SCORES, CONDS = [1, 3, 5, 10], ["proto", "nearest"], ["same", "indoor", "outdoor", "2-session"]
N_WAY, N_UNK, Q, ALPHA = 5, 5, 10, 0.05
EPISODES = int(os.environ.get("EPISODES", 1000))       # per fold and setting


# ---------------------------------------------------------------------------------------------------------- embed
def frames():
    out = []
    for s in range(1, 12):
        for o in range(1, 51):
            fs = sorted(glob.glob(os.path.join(CORE50, f"s{s}", f"o{o}", "*.png")))
            out += [(s, o, i, f) for i, f in enumerate(fs[::10][:30])]
    return out


def embed():
    import cv2
    import torch
    F = frames()
    print(len(F), "frames", flush=True)
    imgs = [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for *_, f in F]
    meta = {k: np.array([x[i] for x in F]) for i, k in enumerate(["sess", "obj", "frame"])}
    for name in ENCODERS:
        f = os.path.join(CACHE, f"core50_{name}.npz")
        if os.path.exists(f):
            continue
        if name == "resnet12_cifar":       # the best embedding of part 1, at its native 32 x 32 resolution
            sys.path.insert(0, os.path.join(ROOT, "src"))
            from model import ResNet12
            net = ResNet12(num_classes=64).cuda().eval()
            net.load_state_dict(torch.load(os.path.join(CACHE, "pretrain.pt"), map_location="cuda"))
            mean, std = np.array((0.5071, 0.4865, 0.4409)), np.array((0.2673, 0.2564, 0.2762))
            x = np.stack([cv2.resize(a, (32, 32), interpolation=cv2.INTER_AREA) for a in imgs]).astype(np.float32)
            x = torch.from_numpy(((x / 255 - mean) / std).transpose(0, 3, 1, 2).astype(np.float32))
            with torch.no_grad():
                Z = torch.cat([net(x[i:i + 1000].cuda()).float().cpu() for i in range(0, len(x), 1000)]).numpy()
            # SimpleShot CL2N: centre (here on the mean over all CORe50 frames, label-free), then L2-normalise
            Z = Z - Z.mean(0)
            Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        else:
            from teachable.encoders import load_encoder
            enc = load_encoder(name)
            Z = enc(imgs).numpy()
            del enc; torch.cuda.empty_cache()
        np.savez_compressed(f, Z=Z.astype(np.float32), **meta)
        print(name, Z.shape, flush=True)


# -------------------------------------------------------------------------------------------------------- episodes
class Data:
    def __init__(self, name):
        z = np.load(os.path.join(CACHE, f"core50_{name}.npz"))
        self.Z, self.sess, self.obj = z["Z"], z["sess"], z["obj"]
        self.idx = {}
        for i, (s, o) in enumerate(zip(self.sess, self.obj)):
            self.idx.setdefault((int(s), int(o)), []).append(i)
        self.idx = {k: np.array(v) for k, v in self.idx.items()}

    def by_object(self, objs):
        """embeddings[object][session] for teachable.calibrate"""
        return {o: {s: self.Z[self.idx[(s, o)]] for s in range(1, 12)} for o in objs}


def cat(o):
    return (o - 1) // 5


def sessions(cond, rng):
    st = int(rng.choice(INDOOR))
    if cond == "same":
        return [st], st
    if cond == "outdoor":
        return [st], int(rng.choice(OUTDOOR))
    others = [s for s in INDOOR if s != st]
    if cond == "indoor":
        return [st], int(rng.choice(others))
    st2, sq = rng.choice(others, 2, replace=False)
    return [st, int(st2)], int(sq)


def episode(D, objs, k, cond, rng, score):
    pick = rng.choice(objs, N_WAY + N_UNK, replace=False)
    taught, unk = pick[:N_WAY], pick[N_WAY:]
    st, sq = sessions(cond, rng)                # one teaching place (or two) and one query place per episode
    sup, qry, uq = [], [], []
    for o in taught:
        parts, used = [], set()
        for j, s in enumerate(st):              # K frames split over the teaching session(s)
            kk = k // len(st) + (1 if j < k % len(st) else 0)
            if kk == 0:
                continue
            i = rng.permutation(D.idx[(s, o)])[:kk]
            parts.append(i); used |= set(i.tolist())
        sup.append(D.Z[np.concatenate(parts)])
        pool = np.array([i for i in D.idx[(sq, o)] if i not in used])
        qry.append(D.Z[rng.permutation(pool)[:Q]])
    for o in unk:
        uq.append(D.Z[rng.permutation(D.idx[(sq, o)])[:Q]])
    qry, uq = np.vstack(qry), np.vstack(uq)
    Sk, Su = object_scores(sup, qry, score), object_scores(sup, uq, score)
    true = np.repeat(np.arange(N_WAY), Q)
    near = np.repeat([cat(o) in {cat(t) for t in taught} for o in unk], Q)
    return Sk.max(1), Sk.argmax(1) == true, Su.max(1), near


def run(D, objs, k, cond, score, n, seed):
    rng = np.random.default_rng(seed)
    out = {"sk": [], "ok": [], "su": [], "near": []}
    for _ in range(n):
        for key, v in zip(out, episode(D, objs, k, cond, rng, score)):
            out[key].append(v)
    return {key: np.array(v) for key, v in out.items()}       # (episodes, queries)


def metrics(R, t):
    acc_k = R["sk"] >= t
    acc_u = R["su"] >= t
    per_ep = acc_k.mean(1)
    auc = np.mean([roc_auc_score(np.r_[np.ones(R["sk"].shape[1]), np.zeros(R["su"].shape[1])], np.r_[a, b])
                   for a, b in zip(R["sk"][:200], R["su"][:200])])
    near = R["near"]
    return {"taught_accepted": float(acc_k.mean()), "episodes_below_90": float((per_ep < 0.90).mean()),
            "accuracy": float(R["ok"].mean()), "accepted_and_correct": float((acc_k & R["ok"]).mean()),
            "unknown_accepted": float(acc_u.mean()),
            "unknown_accepted_near": float(acc_u[near].mean()) if near.any() else None,
            "unknown_accepted_far": float(acc_u[~near].mean()) if (~near).any() else None, "auroc": float(auc)}


# --------------------------------------------------------------------------------------------------------- analyze
def analyze():
    os.makedirs(OUT, exist_ok=True); os.makedirs(TH_DIR, exist_ok=True)
    folds = [[o for o in range(1, 51) if cat(o) % 2 == f] for f in (0, 1)]   # alternate categories
    R = {"alpha": ALPHA, "episodes": 2 * EPISODES, "folds": [[CATEGORIES[c] for c in range(f, 10, 2)] for f in (0, 1)],
         "encoders": {}}
    for name in ENCODERS:
        if not os.path.exists(os.path.join(CACHE, f"core50_{name}.npz")):
            continue
        D = Data(name)
        E = R["encoders"][name] = {}
        for score in SCORES:
            for k in SHOTS:
                key = f"{score}_k{k}"
                E[key] = {}
                # thresholds from the calibration fold: same-session or cross-session episodes
                th = {}
                for f in (0, 1):
                    cal = folds[1 - f]
                    th[f] = {cal_set: conformal_lower(run(D, cal, k, c, score, EPISODES, 100 + f)["sk"].ravel(), ALPHA)
                             for cal_set, c in [("same", "same"), ("cross", "indoor")]}
                for cond in CONDS:
                    tests = {f: run(D, folds[f], k, cond, score, EPISODES, 10 * f + CONDS.index(cond)) for f in (0, 1)}
                    E[key][cond] = {}
                    for cal_set in ("same", "cross"):
                        ms = [metrics(tests[f], th[f][cal_set]) for f in (0, 1)]
                        E[key][cond][cal_set] = {m: (None if ms[0][m] is None else float(np.mean([x[m] for x in ms])))
                                                 for m in ms[0]}
                    E[key][cond]["threshold"] = {c: float(np.mean([th[f][c] for f in (0, 1)])) for c in ("same", "cross")}
                print(name, key, {c: (round(E[key][c]["cross"]["taught_accepted"], 3),
                                      round(E[key][c]["cross"]["unknown_accepted"], 3),
                                      round(E[key][c]["same"]["taught_accepted"], 3),
                                      round(E[key][c]["cross"]["auroc"], 3)) for c in CONDS}, flush=True)
        json.dump(R, open(os.path.join(OUT, "robot.json"), "w"), indent=1)
        if name != "resnet12_cifar":
            ship(D, name)
    figures(R)


def ship(D, name):
    """Thresholds shipped with the package: calibrated on all 50 CORe50 objects."""
    from teachable.calibrate import taught_scores
    allo = D.by_object(list(range(1, 51)))
    T = {}
    for setting, cross in [("same_session", False), ("cross_session", True)]:
        T[setting] = {}
        for score in SCORES:
            T[setting][score] = {}
            for a in (0.05, 0.1):
                T[setting][score][str(a)] = {str(k): conformal_lower(
                    taught_scores(allo, k, 1000, cross_session=cross, score=score, seed=k), a) for k in [1, 2, 3, 5, 10]}
    T["calibrated_on"] = "CORe50, 50 objects x 11 sessions, every 10th frame; 1,000 five-way episodes per entry"
    json.dump(T, open(os.path.join(TH_DIR, f"{name}.json"), "w"), indent=1)


def figures(R):
    encs = [e for e in ENCODERS if e in R["encoders"]]
    col = {"resnet12_cifar": "#999999", "dinov2_vits14": "#6a8fd6", "dinov2_vitb14": "#1f4e9c", "clip_vitb16": "#c0392b"}
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.3))
    x = np.arange(len(CONDS))
    for j, e in enumerate(encs):
        v = R["encoders"][e]["proto_k5"]
        axs[0].bar(x + (j - 1.5) * 0.2, [v[c]["cross"]["auroc"] for c in CONDS], 0.2, color=col[e], label=ENCODERS[e])
        axs[1].bar(x + (j - 1.5) * 0.2, [v[c]["cross"]["unknown_accepted"] for c in CONDS], 0.2, color=col[e])
    axs[0].set_title("Taught vs untaught (AUROC), 5 shots", fontsize=10); axs[0].set_ylim(0.5, 1)
    axs[1].set_title("Untaught objects accepted at 95 % taught acceptance\n(threshold calibrated across sessions)", fontsize=10)
    for ax in axs[:2]:
        ax.set_xticks(x); ax.set_xticklabels(["same session", "new indoor", "outdoor", "taught in 2 sessions"],
                                             fontsize=8)
        ax.grid(axis="y", alpha=.3)
    axs[0].legend(fontsize=7)
    e = "dinov2_vits14" if "dinov2_vits14" in encs else encs[-1]
    v = R["encoders"][e]["proto_k5"]
    for k, (cal, lab, c) in enumerate([("same", "calibrated in the teaching session", "#e69f00"),
                                       ("cross", "calibrated across sessions", "#2ca02c")]):
        axs[2].bar(x + (k - 0.5) * 0.35, [v[cnd][cal]["taught_accepted"] for cnd in CONDS], 0.35, color=c, label=lab)
    axs[2].axhline(1 - ALPHA, color="k", ls="--", lw=1)
    axs[2].set_title(f"Taught objects accepted, target 95 %\n({ENCODERS[e]}, 5 shots)", fontsize=10)
    axs[2].set_xticks(x); axs[2].set_xticklabels(["same session", "new indoor", "outdoor", "taught in 2 sessions"],
                                                 fontsize=8)
    axs[2].set_ylim(0, 1); axs[2].legend(fontsize=7); axs[2].grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "robot.png"), dpi=130); plt.close()


if __name__ == "__main__":
    {"embed": embed, "analyze": analyze}[sys.argv[1]]()
