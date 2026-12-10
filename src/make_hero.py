"""README figure: what the robot was taught, the same object in a new place, and a similar untaught object.

    python src/make_hero.py      # needs CORe50 and cache/core50_dinov2_vits14.npz -> results/robot/hero.png
"""
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
from robot_study import Data, frames  # noqa: E402
from teachable.memory import object_scores  # noqa: E402

TAUGHT, OTHER, FAR, ST, SQ = 41, 43, 33, 1, 8   # cup o41 taught in session 1, seen in session 8; o43 another cup; o33 a ball


def main():
    D = Data("dinov2_vits14")
    F = {(s, o, i): f for s, o, i, f in frames()}
    th = json.load(open(os.path.join(ROOT, "teachable", "thresholds", "dinov2_vits14.json")))
    t_same, t_cross = th["same_session"]["proto"]["0.05"]["5"], th["cross_session"]["proto"]["0.05"]["5"]
    sup_i = D.idx[(ST, TAUGHT)][[0, 6, 12, 18, 24]]
    sup = D.Z[sup_i]
    def pick(o, lo, hi):           # a typical frame whose score falls in [lo, hi)
        sc = object_scores([sup], D.Z[D.idx[(SQ, o)]], "proto")[:, 0]
        ok = np.where((sc >= lo) & (sc < hi))[0]
        return int(ok[np.argsort(sc[ok])[len(ok) // 2]]) if len(ok) else int(np.argsort(sc)[len(sc) // 2])
    cases = [("my cup, new place", SQ, TAUGHT, pick(TAUGHT, t_cross, t_same)),
             ("another cup, new place", SQ, OTHER, pick(OTHER, t_cross, 1)),
             ("a ball, new place", SQ, FAR, pick(FAR, -1, t_cross))]
    fig, axs = plt.subplots(1, 8, figsize=(17, 3.4), gridspec_kw={"width_ratios": [1] * 5 + [1.2] * 3})
    for j, i in enumerate(sup_i):
        s, o, fr = int(D.sess[i]), int(D.obj[i]), int(np.where(D.idx[(ST, TAUGHT)] == i)[0][0])
        axs[j].imshow(cv2.cvtColor(cv2.imread(F[(s, o, fr)]), cv2.COLOR_BGR2RGB)); axs[j].axis("off")
    axs[2].set_title("taught: 5 images of my cup, in one place (CORe50 session 1)", fontsize=10)
    for ax, (lab, s, o, fr) in zip(axs[5:], cases):
        i = D.idx[(s, o)][fr]
        sc = float(object_scores([sup], D.Z[i:i + 1], "proto")[0, 0])
        ax.imshow(cv2.cvtColor(cv2.imread(F[(s, o, fr)]), cv2.COLOR_BGR2RGB)); ax.axis("off")
        v_same, v_cross = ["my cup" if sc >= t else "I don't know" for t in (t_same, t_cross)]
        ax.set_title(f"{lab} (score {sc:.2f})\nthreshold from one place: {v_same}\nthreshold across places: {v_cross}",
                     fontsize=8.5)
    plt.tight_layout(); plt.subplots_adjust(top=0.78); plt.savefig(os.path.join(ROOT, "results", "robot", "hero.png"), dpi=120); plt.close()


if __name__ == "__main__":
    main()
