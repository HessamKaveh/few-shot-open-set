"""teachable command line.

    teachable teach "my mug" mug1.jpg mug2.jpg mug3.jpg --memory robot.npz    # add (or extend) an object
    teachable recognise frame.jpg [more.jpg ...] --memory robot.npz            # name or "I don't know"
    teachable list --memory robot.npz
"""
import argparse
import os

from .memory import ObjectMemory


def _images(paths):
    import cv2
    out = []
    for p in paths:
        im = cv2.imread(p)
        if im is None:
            raise SystemExit(f"cannot read image {p}")
        out.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="teachable", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("teach", "recognise", "list"):
        p = sp.add_parser(name)
        p.add_argument("--memory", default="teachable_memory.npz")
        if name == "teach":
            p.add_argument("name"); p.add_argument("images", nargs="+")
            p.add_argument("--encoder", default="dinov2_vits14")
            p.add_argument("--score", default="proto", choices=["proto", "nearest"])
            p.add_argument("--alpha", type=float, default=0.05)
        if name == "recognise":
            p.add_argument("images", nargs="+")
    a = ap.parse_args(argv)
    exists = os.path.exists(a.memory)
    if a.cmd == "teach":
        mem = ObjectMemory.load(a.memory) if exists else ObjectMemory(a.encoder, a.score, a.alpha)
        mem.teach(a.name, _images(a.images)).save(a.memory)
        print(f"taught {a.name!r} with {len(a.images)} image(s); memory holds {len(mem.names)} object(s): "
              + ", ".join(f"{n} ({len(s)})" for n, s in zip(mem.names, mem.support)))
        return
    if not exists:
        raise SystemExit(f"{a.memory} not found: teach an object first")
    mem = ObjectMemory.load(a.memory)
    if a.cmd == "list":
        for n, s in zip(mem.names, mem.support):
            print(f"{n}: {len(s)} image(s), threshold {mem.threshold(n):.3f}")
        return
    for p, (name, s) in zip(a.images, mem.recognise(_images(a.images))):
        label = name if name else "I don't know"
        print(f"{p}: {label} (score {s:.3f})")


if __name__ == "__main__":
    main()
