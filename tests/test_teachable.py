import json

import numpy as np
import pytest

from teachable import ObjectMemory, calibrate, conformal_lower, object_scores, taught_scores
from teachable import memory as memmod


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def fake_objects(n_obj=12, n_sess=4, n=30, d=32, shift=0.6, seed=0):
    """Each object has a direction; each session adds a shared offset (background / lighting) plus noise."""
    rng = np.random.default_rng(seed)
    centres = unit(rng.normal(size=(n_obj, d)))
    sess_off = rng.normal(size=(n_sess, d)) * shift / np.sqrt(d)
    return {o: {s: unit(centres[o] + sess_off[s] + rng.normal(size=(n, d)) * 0.25 / np.sqrt(d) * 3)
                for s in range(n_sess)} for o in range(n_obj)}


def test_conformal_lower_rank():
    v = np.arange(1, 20, dtype=float)                 # n = 19 -> floor(20 * 0.1) = 2nd smallest
    assert conformal_lower(v, 0.1) == 2.0
    assert conformal_lower(v[:5], 0.1) == -np.inf     # too few scores: accept everything


def test_object_scores_proto_and_nearest():
    s1 = unit(np.array([[1.0, 0, 0], [1, 1, 0]]))
    s2 = unit(np.array([[0.0, 0, 1]]))
    x = unit(np.array([[1.0, 0, 0]]))
    p = object_scores([s1, s2], x, "proto")
    nn = object_scores([s1, s2], x, "nearest")
    assert nn[0, 0] == pytest.approx(1.0) and p[0, 0] < 1.0 and p[0, 1] == pytest.approx(0.0)


@pytest.mark.parametrize("cross", [False, True])
def test_threshold_accepts_95_percent_of_new_objects(cross):
    """Calibrated on some objects, the threshold accepts ~95 % of taught queries of other objects."""
    E = fake_objects(n_obj=40)
    cal = {o: E[o] for o in range(20)}
    test = {o: E[o] for o in range(20, 40)}
    t = calibrate(cal, k=5, alpha=0.05, n_episodes=400, cross_session=cross)
    acc = (taught_scores(test, 5, 400, cross_session=cross, seed=1) >= t).mean()
    assert 0.92 <= acc <= 0.985


def test_cross_session_threshold_is_lower():
    E = fake_objects(shift=1.5)
    same = calibrate(E, 5, n_episodes=300, cross_session=False)
    cross = calibrate(E, 5, n_episodes=300, cross_session=True)
    assert cross < same


def test_memory_teach_recognise_save_load(tmp_path):
    E = fake_objects()
    mem = ObjectMemory(encoder="none", threshold=0.5)
    mem.teach("mug", embeddings=E[0][0][:5]).teach("phone", embeddings=E[1][0][:5])
    mem.teach("mug", embeddings=E[0][0][5:7])
    assert len(mem.support[0]) == 7
    res = mem.recognise(embeddings=np.vstack([E[0][1][:3], E[1][1][:3], -E[2][1][:3]]))
    assert [r[0] for r in res] == ["mug"] * 3 + ["phone"] * 3 + [None] * 3
    f = tmp_path / "m.npz"
    mem.save(f)
    m2 = ObjectMemory.load(f)
    assert m2.names == ["mug", "phone"] and m2.fixed_threshold == 0.5
    assert np.allclose(m2.support[0], mem.support[0])


def test_shipped_threshold_lookup(tmp_path, monkeypatch):
    T = {"cross_session": {"proto": {"0.05": {"1": 0.4, "3": 0.5, "5": 0.6}}}}
    json.dump(T, open(tmp_path / "enc.json", "w"))
    monkeypatch.setattr(memmod, "TH_DIR", str(tmp_path))
    assert memmod.shipped_threshold("enc", 4) == 0.5           # largest calibrated k <= 4
    assert memmod.shipped_threshold("enc", 50) == 0.6
    assert memmod.shipped_threshold("enc", 1) == 0.4
