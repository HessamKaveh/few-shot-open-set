"""Teach a robot new objects from a few images, and let it say "I don't know".

    from teachable import ObjectMemory
    mem = ObjectMemory("dinov2_vits14")          # frozen encoder + a shipped acceptance threshold
    mem.teach("my mug", mug_images)              # a few RGB images per object
    mem.teach("screwdriver", driver_images)
    name, score = mem.recognise(image)           # name is None -> "I don't know"

The score of an image is its cosine similarity to the nearest taught object ("proto": the object's mean embedding,
or "nearest": its closest taught image). An image is accepted if the score reaches a threshold t chosen by split
conformal prediction on *other* objects, so that a new image of a taught object is accepted with probability
>= 1 - alpha. The shipped thresholds were calibrated on CORe50 with teaching and recognition in different sessions
(other background, lighting and hand), see the README. Recalibrate with `teachable.calibrate` for your own camera.
"""
import json
import os

import numpy as np

TH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thresholds")


def object_scores(support, x, score="proto"):
    """Similarity of each row of x to each taught object. support: list of (k_i, d) normalised arrays."""
    if score == "proto":
        P = np.stack([s.mean(0) / np.linalg.norm(s.mean(0)) for s in support])
        return x @ P.T
    return np.stack([(x @ s.T).max(1) for s in support], 1)


def conformal_lower(scores, alpha):
    """Accept if score >= t: the floor((n+1) alpha)-th smallest calibration score (-inf if n is too small)."""
    v = np.sort(np.asarray(scores))
    j = int(np.floor((len(v) + 1) * alpha))
    return -np.inf if j < 1 else float(v[j - 1])


def shipped_threshold(encoder, k, score="proto", alpha=0.05, setting="cross_session"):
    """Threshold for objects taught with k images; uses the largest calibrated k <= k (more permissive)."""
    f = os.path.join(TH_DIR, f"{encoder}.json")
    if not os.path.exists(f):
        raise FileNotFoundError(f"no shipped thresholds for {encoder}; calibrate your own (teachable.calibrate)")
    T = json.load(open(f))[setting][score][str(alpha)]
    ks = sorted(int(x) for x in T)
    use = max([x for x in ks if x <= k], default=ks[0])
    return T[str(use)]


class ObjectMemory:
    def __init__(self, encoder="dinov2_vits14", score="proto", alpha=0.05, threshold=None, device=None):
        self.encoder_name = encoder if isinstance(encoder, str) else getattr(encoder, "name", "custom")
        self._enc = encoder if callable(encoder) else None
        self._device = device
        self.score, self.alpha, self.fixed_threshold = score, alpha, threshold
        self.names, self.support = [], []

    @property
    def encoder(self):
        if self._enc is None:
            from .encoders import load_encoder
            self._enc = load_encoder(self.encoder_name, self._device)
        return self._enc

    def embed(self, images):
        z = self.encoder(list(images))
        return z.numpy() if hasattr(z, "numpy") else np.asarray(z)

    def teach(self, name, images=None, embeddings=None):
        z = np.asarray(embeddings) if embeddings is not None else self.embed(images)
        if name in self.names:
            i = self.names.index(name); self.support[i] = np.vstack([self.support[i], z])
        else:
            self.names.append(name); self.support.append(z)
        return self

    def threshold(self, name=None):
        if self.fixed_threshold is not None:
            return self.fixed_threshold
        k = len(self.support[self.names.index(name)]) if name else min(len(s) for s in self.support)
        return shipped_threshold(self.encoder_name, k, self.score, self.alpha)

    def recognise(self, images=None, embeddings=None):
        """(name or None, score) for one image, or a list of them for several."""
        single = embeddings is None and not isinstance(images, (list, tuple))
        z = np.asarray(embeddings) if embeddings is not None else self.embed([images] if single else images)
        z = np.atleast_2d(z)
        S = object_scores(self.support, z, self.score)
        best = S.argmax(1)
        out = []
        for i, b in enumerate(best):
            s = float(S[i, b])
            out.append((self.names[b] if s >= self.threshold(self.names[b]) else None, s))
        return out[0] if single else out

    def save(self, path):
        np.savez(path, names=np.array(self.names), encoder=self.encoder_name, score=self.score, alpha=self.alpha,
                 threshold=np.nan if self.fixed_threshold is None else self.fixed_threshold,
                 **{f"s{i}": s for i, s in enumerate(self.support)})

    @classmethod
    def load(cls, path, encoder=None, device=None):
        z = np.load(path)
        t = float(z["threshold"])
        m = cls(encoder or str(z["encoder"]), str(z["score"]), float(z["alpha"]), None if np.isnan(t) else t, device)
        m.names = [str(n) for n in z["names"]]
        m.support = [z[f"s{i}"] for i in range(len(m.names))]
        return m
