# teachable: can a robot taught a few objects say "I don't know"?

[![CI](https://github.com/HessamKaveh/few-shot-open-set/actions/workflows/ci.yml/badge.svg)](https://github.com/HessamKaveh/few-shot-open-set/actions/workflows/ci.yml) ![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24465855.svg)](https://doi.org/10.5281/zenodo.24465855)

A user shows a robot five objects, a few images each, and the robot should recognise them later. It will also see objects nobody taught it, and then it should say "I don't know" instead of picking one of the five. **`teachable`** does this with a frozen foundation-model encoder (DINOv2 or CLIP), nearest-prototype recognition and a conformal acceptance threshold. The repository also holds the two studies behind it. Part 1 asks how well this works on CIFAR-100. Part 2 asks what happens with 50 real hand-held objects when the robot meets them in a different place from where it was taught.

<p align="center"><img src="results/robot/hero.png" width="100%"></p>

*DINOv2 ViT-S/14, five teaching images. A threshold calibrated in the place of teaching rejects the robot's own cup in a new place. A threshold calibrated across places accepts it, and also accepts someone else's cup. Frames chosen to illustrate the typical case; the rates are in the table below.*

## Quickstart

```bash
pip install "teachable[encoders] @ git+https://github.com/HessamKaveh/few-shot-open-set"
teachable teach "my mug" mug1.jpg mug2.jpg mug3.jpg mug4.jpg mug5.jpg --memory robot.npz
teachable teach "screwdriver" driver*.jpg --memory robot.npz
teachable recognise frame.jpg --memory robot.npz          # frame.jpg: my mug (score 0.63)   or   I don't know
```

```python
from teachable import ObjectMemory, calibrate

mem = ObjectMemory("dinov2_vits14")        # shipped threshold: >= 95 % of taught objects accepted in a new place
mem.teach("my mug", mug_images)            # RGB arrays or PIL images
name, score = mem.recognise(frame)         # name is None -> "I don't know"

# your own camera: embeddings of a few *other* objects, seen in at least two places
t = calibrate(embeddings, k=5)             # embeddings[object][place] = (n, d) array
mem = ObjectMemory("dinov2_vits14", threshold=t)
```

Shipped thresholds exist for `dinov2_vits14` (default), `dinov2_vitb14` and `clip_vitb16`, for 1 to 10 teaching images, α = 0.05 or 0.1, and for teaching and recognition in the same place or in different places.

---

## Part 2: real objects, and a new place

**Data.** CORe50 (Lomonaco & Maltoni, 2017): 50 hand-held household objects in 10 categories of 5 (plug adapters, phones, scissors, light bulbs, cans, glasses, balls, markers, cups, remote controls). Each is filmed in 11 sessions with different backgrounds, lighting and hands, 8 indoors and 3 outdoors. Every 10th frame is used, which gives 30 frames per object and session (16,500 images).

**Episode.** 5 taught objects with K frames each from one indoor session, then 10 frames of each taught object and 10 frames of each of 5 untaught objects, all from the query session:

* **same place**: the teaching session (other frames),
* **new place**: another indoor session, or an outdoor session,
* **taught in two places**: the K frames split over two indoor sessions, queried in a third one.

An untaught object is **near** if it shares a category with a taught one (someone else's cup) and **far** otherwise. Objects are split into two folds of five categories. The threshold is calibrated on one fold and tested on the other, then the folds swap (2,000 episodes per setting). The score is the cosine similarity to the nearest prototype. The **ResNet-12** of part 1 (trained on 64 CIFAR classes, 32 × 32 px) is the baseline, and three frozen foundation encoders are compared with it.

| # | Question | Finding |
|---|---|---|
| 1 | **Does the CIFAR-trained model of part 1 work on real objects?** | **No.** In a new place it separates taught from untaught objects with AUROC 0.60 (chance 0.5) and recognises the taught object 50 % of the time (5 shots). |
| 2 | **Do foundation models fix that?** | **Recognition, yes. "I don't know", partly.** Frozen DINOv2 ViT-S/14 recognises taught objects in a new place **88 %** of the time with 5 images (91 % with 10, nearest image), with AUROC 0.81. CLIP ViT-B/16 is similar (87 %, 0.81). The larger DINOv2 ViT-B/14 is no better (88 %, 0.79). |
| 3 | **Does a threshold set where the robot was taught still work elsewhere?** | **No.** Calibrated in the teaching place, it accepts 95 % of taught objects there, but in a new place it accepts only **29 %** (DINOv2-S, 5 shots; 16 to 66 % across encoders, shot counts and new places). In 98 % of episodes fewer than 90 % are accepted. The background and lighting of the place weigh as much as the object. |
| 4 | **Can the threshold be calibrated for a new place in advance?** | **Yes, with other objects.** A threshold calibrated on episodes that teach in one session and query in another, using only *other* objects, accepts **93.6 %** of taught objects in a new indoor place and 94.8 % outdoors (target 95 %). Because the place affects all objects of an episode together, 19 % of single episodes still fall below 90 %. |
| 5 | **What does that cost?** | **Most similar objects get through.** At that threshold, 66 % of untaught objects in a new place are accepted: **84 % of near ones** (another cup) and 35 % of far ones. In the teaching place the same threshold is far too permissive (96 % accepted), so the threshold has to match where the robot is. |
| 6 | **Do more images, or teaching in two places, help?** | **A little.** From 1 to 10 images, AUROC in a new place rises from 0.78 to 0.82 and untaught acceptance falls from 73 % to 65 % (63 % with the nearest image instead of the prototype). Spreading 5 images over two places raises AUROC by 0.014 and taught acceptance to 96.9 %, but with a threshold calibrated for one teaching place, 74 % of untaught objects get in. |

Numbers are for DINOv2 ViT-S/14 unless stated. All settings, encoders and scores are in `results/robot/robot.json`.

![robot](results/robot/robot.png)

**Practical takeaway.** A frozen foundation encoder plus a handful of images is enough to recognise taught objects in a new place most of the time. A calibrated "I don't know" is achievable for the *taught* side, if the threshold is calibrated across places on other objects. Rejecting *similar* untaught objects is not: 84 % of same-category objects are accepted. A robot that must not confuse my cup with yours needs a second check, such as asking the user or comparing more views, rather than a better threshold.

Reproduce part 2 (CORe50 `core50_128x128.zip` from https://vlomonaco.github.io/core50/):

```bash
pip install -r requirements.txt && pip install -e ".[encoders]"
export CORE50_DIR=/path/to/core50_128x128
python src/robot_study.py embed      # 16,500 frames x 4 encoders -> cache/ (~10 min on an RTX 500 Ada; ResNet-12 needs cache/pretrain.pt from part 1)
python src/robot_study.py analyze    # results/robot/, teachable/thresholds/*.json (~20 min)
python src/make_hero.py              # results/robot/hero.png
```

---

## Part 1: CIFAR-100, how well do taught and untaught objects separate?

Few-shot learning is usually evaluated as a **closed** problem: teach N new classes with K images each, then test only
on images of those N classes. A robot taught five new objects by a user will also see objects it was **never taught**,
and in that case it should say "I don't know" rather than pick one of the five.

This project measures how well that works. It uses two standard few-shot embeddings, prototype classification and a
conformal acceptance threshold, and evaluates them on 2,000 open-set episodes from CIFAR-100 classes never seen
during training.

![shots](results/figures/shots.png)

### Key findings (part 1)

Each test episode teaches 5 novel classes with K images each, then queries 75 images of the taught classes and
75 images of 5 other novel classes that were **not taught**. Each number is a mean over 2,000 episodes, and all ±
values are 95 % CIs below 0.01.

| # | Question | Finding |
|---|----------|---------|
| 1 | **How well are taught and untaught objects separated?** | Poorly. The best model (ResNet-12, 20 shots) reaches **AUROC 0.85**. Conv4 ProtoNet stays at **0.62 to 0.71**. For comparison, closed-set 5-way accuracy is 87 % and 79 %. |
| 2 | **If the robot must accept 95 % of taught objects, how many unknown objects slip through?** | Most of them: **59 %** at best (ResNet-12, 20 shots), 69 % at 5 shots and **81 to 89 %** for ProtoNet. In practice the robot almost never says "I don't know". |
| 3 | **Do more shots help?** | For closed-set accuracy, yes: ProtoNet gains +7 points from 5 to 20 shots. For rejecting unknowns, much less: AUROC improves by only +0.02 and false accepts by 2 points. Teaching more examples does not teach the robot what it has *not* been taught. |
| 4 | **Is softmax confidence a good "I don't know" score?** | No. Max softmax probability, the most common default, is worse than plain **distance to the nearest prototype** in every setting: AUROC 0.74 vs 0.85, and false accepts of 88 % vs 59 % (ResNet-12, 20 shots). |
| 5 | **Are similar unknowns harder?** | Yes. An unknown from the same CIFAR superclass as a taught class (e.g. taught *palm tree*, unknown *pine tree*) is harder to reject. For ResNet-12 at 20 shots, AUROC is 0.80 for near unknowns vs 0.86 for far ones. |
| 6 | **Does a threshold calibrated on other classes transfer to new ones?** | Yes, surprisingly well. A threshold set on 16 held-out validation classes accepts **95.2 to 96.4 %** of taught objects on the 20 novel classes. With 5 to 20 shots only **3 to 5 %** of episodes fall below 90 %, close to the 2.4 % expected from sampling 75 queries alone. Within-episode leave-one-out thresholds, which need no extra data, are too conservative (97 to 100 % acceptance) and reject even fewer unknowns. With softmax they reject nothing. |

**Bottom line:** the acceptance side of the problem is solved, because a conformal threshold reliably keeps 95 % of
taught objects. The rejection side is not: the embeddings simply do not separate "one of my 5 objects" from "some
other object" well enough. For a robot this means few-shot recognition must be paired with a separate novelty
check, or with asking the user.


### 1.1 Setup

**Data.** CIFAR-100 (32 × 32 px, 600 images per class), split CIFAR-FS-style into **64 base / 16 validation / 20
novel classes** by a seeded permutation (`results/split.json`). The embeddings are trained on base classes only.
Thresholds and temperatures are tuned on validation classes only. Every number reported is on novel classes. The
20 novel classes are beetle, dinosaur, elephant, forest, kangaroo, lawn mower, motorcycle, orchid, palm tree, pine
tree, porcupine, rocket, shark, skyscraper, snail, snake, spider, tiger, tractor and whale. Six CIFAR superclasses
contain two or three of them (e.g. palm/pine tree, snail/spider, lawn mower/rocket/tractor), which gives the "near"
unknowns.

**Open-set episode.** 10 novel classes are drawn at random. 5 are *taught* (K support images each, plus 15 queries
each) and 5 are *unknown* (15 queries each). The robot has to classify the taught queries and reject the unknown
ones. K ∈ {1, 5, 10, 20}, with 2,000 episodes per K.

**Embeddings.**

| model | training on base classes | closed-set 5-way accuracy (1 / 5 / 10 / 20 shots) |
|---|---|---|
| Conv4 ProtoNet (Snell et al., 2017) | episodic, 20-way 5-shot, 30,000 episodes, Adam | 50.7 / 72.3 / 76.7 / 79.4 % |
| ResNet-12 pre-trained (Tian et al., 2020) | plain 64-way classification, 60 epochs; SimpleShot CL2N features | 63.0 / 80.8 / 84.4 / 86.8 % |

Both classify a query by the nearest class prototype (mean support embedding). The 5-shot ProtoNet number is in line
with published CIFAR-FS results (72.0 %). At 1 shot it is lower, because the model was trained with 5-shot episodes only. The ResNet-12 is a few points below published RFS numbers (short training, no
distillation, different split).

**"I don't know" scores.** A query's score is high if it looks like a taught class:

* **distance**: negative squared distance to the nearest prototype,
* **MSP**: max softmax probability over the 5 prototypes, with a temperature fitted on validation episodes,
* **relative distance**: distance divided by the spread of the support set in that episode.

**Acceptance threshold.** Accept a query if its score ≥ t. The threshold is chosen conformally, as the
⌊(n+1)·α⌋-th smallest score of n calibration scores with α = 0.05, so that ≥ 95 % of taught objects are accepted:

* **global**: calibration scores pooled from 1,000 episodes over the 16 *validation* classes,
* **leave-one-out (LOO)**: inside each test episode, each support image is scored against its own class prototype
  computed without it. This needs no extra data, only K ≥ 2.

### 1.2 Results

#### 1.2.1 Separating taught from unknown objects (AUROC, per episode)

| model | score | 1 shot | 5 shots | 10 shots | 20 shots | 20 shots, near / far unknowns |
|---|---|---|---|---|---|---|
| ProtoNet | distance | 0.625 | 0.694 | 0.706 | 0.712 | 0.664 / 0.722 |
| ProtoNet | MSP | 0.563 | 0.646 | 0.667 | 0.677 | 0.673 / 0.678 |
| ResNet-12 | distance | 0.715 | 0.814 | 0.838 | **0.847** | 0.797 / 0.856 |
| ResNet-12 | MSP | 0.644 | 0.707 | 0.726 | 0.742 | 0.726 / 0.745 |

Relative distance gives exactly the same AUROC as distance, because dividing by a per-episode constant does not
change the ranking within an episode.

#### 1.2.2 At 95 % acceptance of taught objects: how many unknowns get in?

![false accept](results/figures/false_accept.png)

| model | threshold | score | taught accepted | **unknown accepted** | episodes < 90 % accepted |
|---|---|---|---|---|---|
| ProtoNet, 5 shots | global | distance | 95.3 % | 83.0 % | 3.3 % |
| ProtoNet, 20 shots | global | distance | 95.3 % | 81.1 % | 3.1 % |
| ResNet-12, 5 shots | global | distance | 95.4 % | 68.5 % | 4.9 % |
| ResNet-12, 20 shots | global | distance | 95.2 % | **59.0 %** | 3.6 % |
| ResNet-12, 20 shots | global | MSP | 97.1 % | 88.1 % | 2.2 % |
| ResNet-12, 20 shots | global | relative distance | 93.4 % | 54.8 % | **22.1 %** |
| ResNet-12, 20 shots | LOO | distance | 97.8 % | 74.2 % | 1.0 % |
| ResNet-12, 20 shots | LOO | MSP | 99.9 % | 99.5 % | 0.0 % |

Relative distance rejects slightly more unknowns, but it breaks the acceptance guarantee: the support spread is a
noisy per-episode estimate, and 22 % of episodes fall below 90 %.

#### 1.2.3 Does the acceptance guarantee hold per episode?

![acceptance](results/figures/acceptance.png)

A conformal threshold guarantees 95 % acceptance *on average*. A user, however, experiences single episodes. With
75 taught queries, binomial sampling alone puts 2.4 % of episodes below 90 % even with a perfect threshold. The
global distance threshold gives 3 to 5 % at 5 to 20 shots (9 % for ProtoNet at 1 shot), so moving from validation to novel classes adds very little
episode-to-episode variation. The LOO threshold is over-conservative: a support image scored against a prototype
built from K−1 images is further away than a query scored against all K, so the threshold drops and almost
everything is accepted.

## Limitations

* Part 1 uses CIFAR-100 at 32 × 32 px, far from a robot camera. Part 2 uses real objects, but they are held in a hand close to the camera, centred and filling most of the image. A robot that must first find the object in a cluttered scene adds detection errors on top.
* CORe50 has 50 objects in 10 categories. "Near" unknowns are limited to those categories, and with 5 objects per category the folds are small. Each table entry is the mean over the two folds, and other object sets could give different numbers.
* The shipped thresholds were calibrated on all 50 CORe50 objects and all 11 sessions. They hold for a new place in the sense of part 2, not for every camera. `calibrate` exists for that.
* Only prototype and nearest-image scores on frozen encoders were tested. Fine-tuning, background-aware scores or methods trained for open-set recognition (PEELER, SnaTCHer) might reject more unknowns.
* One training run per part-1 embedding. The intervals cover episode sampling, not training randomness.

## Reproduce part 1

```bash
pip install -r requirements.txt
# CIFAR-100 as npz (X, fine, coarse, fine_names, coarse_names) in $CIFAR_DIR, see src/data.py
python src/train.py --method protonet --episodes 30000   # ~45 min on an RTX 500 Ada (4 GB)
python src/train.py --method pretrain --epochs 60        # ~30 min
python src/evaluate.py                                   # 2,000 episodes x 4 shot settings -> results/
```

```
src/data.py      CIFAR-100 loading, seeded 64/16/20 class split, superclass map
src/model.py     Conv4 and ResNet-12 embeddings
src/train.py     episodic ProtoNet training and plain 64-way pre-training
src/evaluate.py  open-set episodes, scores, global and LOO conformal thresholds, figures
src/robot_study.py  part 2: CORe50 embeddings, same / new place episodes, thresholds shipped with the package
src/make_hero.py    README figure
teachable/memory.py     ObjectMemory (teach, recognise, save / load), conformal threshold
teachable/calibrate.py  thresholds from your own objects and places
teachable/encoders.py   DINOv2 ViT-S/14, ViT-B/14, CLIP ViT-B/16 (frozen)
teachable/cli.py        teachable teach | recognise | list
```

The earlier version of this repository (Prototypical Networks on Omniglot) is still in the git history.

## References

* Snell, Swersky, Zemel. *Prototypical Networks for Few-shot Learning.* NeurIPS 2017.
* Tian, Wang, Krishnan, Tenenbaum, Isola. *Rethinking Few-Shot Image Classification: a Good Embedding Is All You Need?* ECCV 2020.
* Wang, Chao, Weinberger, van der Maaten. *SimpleShot: Revisiting Nearest-Neighbor Classification for Few-Shot Learning.* 2019.
* Bertinetto, Henriques, Torr, Vedaldi. *Meta-learning with differentiable closed-form solvers* (CIFAR-FS). ICLR 2019.
* Liu et al. *Few-Shot Open-Set Recognition using Meta-Learning* (PEELER). CVPR 2020.
* Jeong et al. *Few-shot Open-set Recognition by Transformation Consistency* (SnaTCHer). CVPR 2021.
* Lomonaco, Maltoni. *CORe50: a New Dataset and Benchmark for Continuous Object Recognition.* CoRL 2017.
* Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR 2024.
* Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP). ICML 2021.
* Vovk, Gammerman, Shafer. *Algorithmic Learning in a Random World.* 2005.

## Citation

If you use this code, please cite it (metadata in [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{kaveh2026_few_shot_open_set,
  author  = {Kaveh, Hessam},
  title   = {teachable: can a robot taught a few objects say "I don't know"?},
  year    = {2026},
  version = {2.0.0},
  doi     = {10.5281/zenodo.24465855},
  url     = {https://github.com/HessamKaveh/few-shot-open-set},
  license = {MIT}
}
```

---

**Author:** Hessam Kaveh, Research Fellow, Italian Institute of Technology (IIT)

License: MIT
