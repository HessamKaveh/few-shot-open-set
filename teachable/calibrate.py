"""Calibrate an acceptance threshold on your own objects and camera.

You need embeddings of a few objects (not the ones the robot will be taught) seen in at least two sessions, e.g.
two places or two days. Episodes teach k images from one session and score images of the same object from another
session; the threshold is the conformal lower quantile of those scores.

    t = calibrate(embeddings, k=5)       # embeddings[object][session] = (n, d) normalised array
    mem = ObjectMemory("dinov2_vits14", threshold=t)
"""
import numpy as np

from .memory import conformal_lower, object_scores


def taught_scores(embeddings, k, n_episodes=2000, n_way=5, n_query=10, cross_session=True, score="proto", seed=0):
    """Scores of taught-object queries in random open-set episodes (the score each query gets for its own object
    is not used; what matters is the max over taught objects, as at test time)."""
    rng = np.random.default_rng(seed)
    objs = list(embeddings)
    out = []
    sess = sorted(set.intersection(*[set(embeddings[o]) for o in objs]))
    for _ in range(n_episodes):
        taught = rng.choice(len(objs), min(n_way, len(objs)), replace=False)
        st = sess[rng.integers(len(sess))]                      # one teaching and one query session per episode
        others = [s for s in sess if s != st] if cross_session and len(sess) > 1 else [st]
        sq = others[rng.integers(len(others))]
        sup, qry = [], []
        for o in taught:
            Et, Eq = embeddings[objs[o]][st], embeddings[objs[o]][sq]
            i = rng.permutation(len(Et))
            sup.append(Et[i[:k]])
            pool = i[k:] if sq == st else rng.permutation(len(Eq))
            qry.append(Eq[pool[:n_query]])
        S = object_scores(sup, np.vstack(qry), score)
        out.append(S.max(1))
    return np.concatenate(out)


def calibrate(embeddings, k, alpha=0.05, **kw):
    return conformal_lower(taught_scores(embeddings, k, **kw), alpha)
