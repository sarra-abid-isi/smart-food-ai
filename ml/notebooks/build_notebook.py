"""Generates smartfood_training.ipynb (run: python build_notebook.py).

Keeping the notebook as Python source makes it easy to review and version.
"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

# --------------------------------------------------------------------------- #
md(r"""
# SmartFood AI — Food classifier: dataset, training and evaluation

Run this notebook **top to bottom** in Google Colab (`Runtime → Change runtime type → T4 GPU`).

| Part | What happens |
|---|---|
| 1 | Environment, versions, seeds |
| 2 | Download Fruits-360 and **inspect the real folders** (nothing is assumed) |
| 3 | Map dataset folders to the app's food classes |
| 4 | Leak-free train / validation / test split + duplicate check |
| 5 | Class counts and sample images |
| 6 | Fruits cut out and placed on **new backgrounds** (closer to phone photos); baseline CNN, EfficientNet-B0 (primary), MobileNetV3-Small (light) |
| 7 | Model selection **on validation only** (images on new backgrounds) + uncertainty thresholds |
| 8 | **One** final evaluation on the held-out test set (original images and on new backgrounds) |
| 9 | Real-world test on your own phone photos |
| 10 | Export `model.pth`, `class_names.json`, `model_config.json`, `training_report.json` |

> Every number in the report must come from the outputs of this notebook. Do not copy
> numbers from papers or from other projects.

**Speed.** Colab gives the T4 GPU only 2 CPU cores. Earlier versions decoded and augmented every
image with PIL on those 2 cores *every epoch* (~25 ms per image), so the GPU was idle most of the
time and a full run took hours. Now every image is decoded **once** and kept in memory, the
augmentations run **on the GPU**, and training uses **mixed precision** (float16 tensor cores).
*Run all*, upload your phone photos (or press *Cancel*) when asked in section 2, and the rest
runs unattended. The notebook prints the time of every step and saves the total in
`training_report.json`.
""")

# --------------------------------------------------------------------------- #
md("## 1. Environment")
code(r"""
!pip -q install imagehash scikit-learn pandas pillow-heif
""")
code(r"""
import os, io, sys, json, math, time, random, re, shutil, hashlib, platform, subprocess, zipfile
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import imagehash
import torch, torchvision
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix, ConfusionMatrixDisplay)
try:
    from pillow_heif import register_heif_opener   # lets PIL open iPhone .heic photos
    register_heif_opener()
except ImportError:
    print("pillow-heif not installed: .heic photos cannot be read (convert them to .jpg).")

RUN_T0 = time.time()
IN_COLAB = "google.colab" in sys.modules
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"                  # float16 mixed precision on the GPU (T4 tensor cores)
N_THREADS = min(32, 2 * (os.cpu_count() or 1))   # threads used to decode / hash the images

ENV = {
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "device": str(DEVICE),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "cpu_count": os.cpu_count(),
    "colab": IN_COLAB,
    "run_started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
print(json.dumps(ENV, indent=2))
if DEVICE.type == "cpu":
    print("WARNING: no GPU. In Colab use Runtime > Change runtime type > T4 GPU.")
""")
code(r"""
SEED = 42
# Fast by default: cuDNN benchmarks its kernels and keeps the fastest ones, so two runs can differ
# very slightly. Set SMARTFOOD_DETERMINISTIC=1 for bit-for-bit repeatable runs (slower on the GPU).
DETERMINISTIC = os.environ.get("SMARTFOOD_DETERMINISTIC", "0") == "1"

def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = DETERMINISTIC
    torch.backends.cudnn.benchmark = not DETERMINISTIC

set_seed()
""")

# --------------------------------------------------------------------------- #
md(r"""
## 2. Download and inspect the dataset

**Fruits-360** (Mihai Oltean): fruits and vegetables filmed while rotating, background removed,
images resized to 100×100. Official repository: <https://github.com/fruits-360> (also on Kaggle).

The cell below clones the 100×100 version, records the exact **commit** (dataset version) and prints
the **LICENSE file** so you can quote it in the report. Do not rely on someone else's description of
the licence: read the printed text.

Settings you can change:
* `DATA_ROOT`: where the dataset lives (an environment variable overrides it).
* `QUICK_TEST = True`: very small run to check that everything works end to end (a few minutes).
""")
code(r"""
DATASET_URL = "https://github.com/fruits-360/fruits-360-100x100.git"
DATA_ROOT = Path(os.environ.get("SMARTFOOD_DATA_ROOT", "/content/fruits-360-100x100"))
WORK_DIR = Path(os.environ.get("SMARTFOOD_WORK_DIR", "/content/smartfood_work"))
QUICK_TEST = os.environ.get("SMARTFOOD_QUICK_TEST", "0") == "1"
# ImageNet weights are downloaded by torchvision; keep True (False only for offline smoke tests)
PRETRAINED = os.environ.get("SMARTFOOD_PRETRAINED", "1") == "1"
WORK_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_ROOT.exists():
    # --depth 1: only the latest version (saves time and disk space)
    subprocess.run(["git", "clone", "--depth", "1", DATASET_URL, str(DATA_ROOT)], check=True)

def git(*args):
    try:
        return subprocess.run(["git", "-C", str(DATA_ROOT), *args], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None

DATASET_INFO = {
    "name": "Fruits-360 (100x100)",
    "source": DATASET_URL,
    "commit": git("rev-parse", "HEAD"),
    "commit_date": git("log", "-1", "--format=%cI"),
    "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
print(json.dumps(DATASET_INFO, indent=2))

license_files = [p for p in DATA_ROOT.iterdir() if p.name.lower().startswith("licen")]
for lf in license_files:
    print(f"\n===== {lf.name} =====")
    print(lf.read_text(errors="ignore")[:1500])
if not license_files:
    print("No LICENSE file found at the repository root: check the README / GitHub page.")
""")
code(r"""
# Inspect the top level and find the training / test folders (names are NOT assumed).
print("Top-level entries:", sorted(p.name for p in DATA_ROOT.iterdir()))

def find_dir(root, wanted):
    for p in root.rglob("*"):
        if p.is_dir() and p.name.lower() == wanted.lower() and ".git" not in p.parts:
            return p
    return None

TRAIN_DIR = find_dir(DATA_ROOT, "Training")
TEST_DIR = find_dir(DATA_ROOT, "Test")
print("Training folder:", TRAIN_DIR)
print("Test folder    :", TEST_DIR)
assert TRAIN_DIR and TEST_DIR, "Could not find Training/Test folders: look at the listing above."

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}   # .heic = iPhone photos
def list_images(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)

train_folders = sorted(p for p in TRAIN_DIR.iterdir() if p.is_dir())
test_folders = sorted(p for p in TEST_DIR.iterdir() if p.is_dir())
print(f"\n{len(train_folders)} training class folders, {len(test_folders)} test class folders")
print("First 40 folder names:", [p.name for p in train_folders[:40]])

example = list_images(train_folders[0])[:5]
print("Example file names:", [p.name for p in example])
with Image.open(example[0]) as im:
    print("Example image size / mode:", im.size, im.mode)
""")

md(r"""
### Upload your phone photos now (optional)

Upload **now** one zip (or several) containing either or both of these folders, or press
**Cancel** to skip:

* `real_world_test/<class_name>/*.jpg`: phone photos of foods, used **only to test** the model in
  section 9 (class names = `TARGET_CLASSES` in section 3).
* `backgrounds/*.jpg`: 10–40 phone photos of **empty** places where food is photographed: your
  table, worktop, plates, fridge shelves, a chopping board… (**no food**, no people, nothing private).
  They are used as backgrounds behind the Fruits-360 fruits during training (section 6), so the model
  learns what your real scenes look like. Without them, random synthetic backgrounds are used.
* `smartfood_extra/<class_name>/*.jpg`: your own **labelled** photos used for **training**
  (section 4b), e.g. `smartfood_extra/potato/`. They help the most; use other photos than in
  `real_world_test/`.

Asking here, before training, lets *Run all* finish unattended: an upload box waiting at the end
could let Colab disconnect the idle session and lose the trained model.
""")
code(r"""
REAL_DIR = Path(os.environ.get("SMARTFOOD_REAL_DIR", "/content/real_world_test"))
BACKGROUND_DIR = Path(os.environ.get("SMARTFOOD_BG_DIR", "/content/backgrounds"))
EXTRA_UPLOAD_DIR = Path(os.environ.get("SMARTFOOD_EXTRA_DIR", "/content/smartfood_extra"))
UPLOAD_DIR = Path("/content/_upload")
ASK_FOR_PHOTOS = True   # False: never show the upload box

def unzip(fname, dest):
    # Works with zips made on Windows (Explorer, 7-Zip, PowerShell: '\' in paths), Mac or Linux
    dest = dest.resolve()
    with zipfile.ZipFile(fname) as z:
        for info in z.infolist():
            name = info.filename.replace("\\", "/")
            target = (dest / name).resolve()
            if name.endswith("/") or not target.is_relative_to(dest):   # folders / unsafe paths
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)

def unpack_uploads(names):
    for fname in names:
        try:
            unzip(fname, UPLOAD_DIR)
        except Exception as exc:
            print(f"Could not unzip '{fname}' ({exc}): upload .zip files.")
    # The folders may be at the top of the zip or inside another folder: look for them by name
    for target in (REAL_DIR, BACKGROUND_DIR, EXTRA_UPLOAD_DIR):
        found = sorted((p for p in UPLOAD_DIR.rglob(target.name) if p.is_dir() and "__MACOSX" not in p.parts),
                       key=lambda p: (len(p.parts), str(p))) if UPLOAD_DIR.is_dir() else []   # shallowest first
        if found and not target.exists():
            shutil.move(str(found[0]), str(target))

if IN_COLAB and ASK_FOR_PHOTOS and not any(p.exists() for p in (REAL_DIR, BACKGROUND_DIR, EXTRA_UPLOAD_DIR)):
    from google.colab import files
    print("Upload your zip(s) now (or press Cancel to skip). Training starts after this cell.")
    try:
        uploaded = files.upload()
    except Exception as exc:
        uploaded = {}
        print("Upload skipped:", exc)
    unpack_uploads(uploaded)

def count_images(folder):
    return sum(1 for f in folder.rglob("*") if f.suffix.lower() in IMG_EXT and "__MACOSX" not in f.parts) \
        if folder.is_dir() else 0

for label, folder in (("Labelled photos for training (4b)", EXTRA_UPLOAD_DIR),
                      ("Background photos (section 6)", BACKGROUND_DIR),
                      ("Phone photos for the test (section 9)", REAL_DIR)):
    print(f"{label:38s}: {count_images(folder):4d} images in {folder}")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 3. Choose the app's food classes

Fruits-360 stores each **variety** as its own folder (e.g. several apple varieties). The app needs
**food types**, so varieties are grouped with a simple, documented rule: a folder belongs to a class
when its name starts with the class keyword (`"Apple Golden 1"` → `apple`).

* Edit `TARGET_CLASSES` to choose the classes. Classes with no matching folder are dropped and
  reported, never invented.
* `EXCLUDE_FOLDERS` removes folders that would be wrong for a class (e.g. *sweet potato* is not a potato).
* Packaged products (milk, bread, yoghurt…) are **not** in Fruits-360. Add them with your own photos in
  section 4b, or keep them as manual entries in the app.
""")
code(r"""
TARGET_CLASSES = ["apple", "banana", "orange", "lemon", "pear", "kiwi", "strawberry",
                  "tomato", "potato", "onion", "cucumber", "carrot", "pepper", "eggplant",
                  "cauliflower", "corn"]
EXCLUDE_FOLDERS = ["potato sweet", "pepino"]   # folder-name prefixes to ignore (lower case)

def folder_class(name):
    n = name.lower()
    if any(n.startswith(x) for x in EXCLUDE_FOLDERS):
        return None
    for cls in TARGET_CLASSES:
        if n == cls or n.startswith(cls + " ") or n.startswith(cls + "_"):
            return cls
    return None

class_folders = defaultdict(list)
for f in train_folders:
    cls = folder_class(f.name)
    if cls:
        class_folders[cls].append(f.name)

CLASS_NAMES = [c for c in TARGET_CLASSES if class_folders.get(c)]
missing = [c for c in TARGET_CLASSES if not class_folders.get(c)]
if QUICK_TEST:
    CLASS_NAMES = CLASS_NAMES[:4]

print("Folder -> class mapping (check it!):")
for c in CLASS_NAMES:
    print(f"  {c:12s} <- {class_folders[c]}")
print("\nClasses dropped (no folder found):", missing or "none")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
print("\nclass_to_index =", CLASS_TO_IDX)
""")

# --------------------------------------------------------------------------- #
md(r"""
## 4. Leak-free split

**Why not a random split?** Each Fruits-360 folder comes from a short video of one rotating fruit:
consecutive images are almost identical. A random split would put near-copies in training and
validation and give an over-optimistic score.

What this notebook does:
1. The official `Test` folder is kept as the **held-out test set** (used once, in section 8).
2. Inside each `Training` folder, images are ordered by their frame index and the **last 15 %** of
   frames become **validation** (a contiguous block, so fewer near-copies cross the boundary).
3. Validation/test images that are **exact copies** of a training image are removed; images with
   the **same 16×16 perceptual hash** are removed too, unless that would delete more than 30 % of a
   split (then a warning is printed). All numbers are reported.

Even so, train, validation and test come from the same filming setup. The honest measure of
real-world performance is the **phone-photo test in section 9**.
""")
code(r"""
VAL_FRACTION = 0.15
MAX_TRAIN_PER_CLASS = 60 if QUICK_TEST else 1500   # caps training time on Colab
MAX_EVAL_PER_CLASS = 20 if QUICK_TEST else 600

def frame_key(path):
    # file names look like "123_100.jpg", "r_123_100.jpg" or "r2_123_100.jpg"
    m = re.match(r"^(r\d*_)?(\d+)", path.stem)
    return (m.group(1) or "", int(m.group(2))) if m else ("~", 0)

def sample(items, k, seed):
    if len(items) <= k:
        return list(items)
    rng = random.Random(seed)
    return sorted(rng.sample(items, k))

splits = {"train": [], "val": [], "test": []}
for cls in CLASS_NAMES:
    y = CLASS_TO_IDX[cls]
    tr_c, va_c = [], []
    for folder in class_folders[cls]:
        imgs = sorted(list_images(TRAIN_DIR / folder), key=frame_key)
        cut = int(len(imgs) * (1 - VAL_FRACTION))
        tr_c += imgs[:cut]
        va_c += imgs[cut:]
    te_c = [p for folder in class_folders[cls] if (TEST_DIR / folder).is_dir()
            for p in list_images(TEST_DIR / folder)]
    splits["train"] += [(p, y) for p in sample(tr_c, MAX_TRAIN_PER_CLASS, SEED)]
    splits["val"] += [(p, y) for p in sample(va_c, MAX_EVAL_PER_CLASS, SEED + 1)]
    splits["test"] += [(p, y) for p in sample(te_c, MAX_EVAL_PER_CLASS, SEED + 2)]

print({k: len(v) for k, v in splits.items()})
""")
code(r"""
# Duplicates between splits:
#  * exact copies (same bytes, MD5)              -> always removed
#  * same 16x16 perceptual hash (near-identical) -> removed, unless that would delete
#    more than 30 % of a split (then only exact copies are removed and a warning is printed,
#    because frames of one rotating fruit can share a hash without being copies).
# Each file is read once and the hashes are computed in parallel threads.
def file_hashes(path):
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        return hashlib.md5(data).hexdigest(), str(imagehash.phash(im.convert("RGB"), hash_size=16))

t0 = time.time()
all_paths = sorted({p for items in splits.values() for p, _ in items})
with ThreadPoolExecutor(N_THREADS) as ex:
    HASHES = dict(zip(all_paths, ex.map(file_hashes, all_paths)))
train_md5 = {HASHES[p][0] for p, _ in splits["train"]}
train_ph = {HASHES[p][1] for p, _ in splits["train"]}
DUPLICATES_REMOVED = {}
for name in ("val", "test"):
    items = splits[name]
    exact = [HASHES[p][0] in train_md5 for p, _ in items]
    near = [HASHES[p][1] in train_ph for p, _ in items]
    near_rate = sum(near) / max(1, len(items))
    if near_rate <= 0.30:
        drop = [e or n for e, n in zip(exact, near)]
        rule = "exact + near-identical"
    else:
        drop = exact
        rule = "exact only"
        print(f"WARNING: {near_rate:.0%} of {name} shares a perceptual hash with training images; "
              "only exact copies removed. Mention this in the report (same-video frames).")
    splits[name] = [it for it, d in zip(items, drop) if not d]
    DUPLICATES_REMOVED[name] = {"removed": int(sum(drop)), "rule": rule,
                                "near_identical_rate": round(near_rate, 4)}
print("Duplicate check:", json.dumps(DUPLICATES_REMOVED, indent=2))
for name in ("val", "test"):
    assert splits[name], f"The {name} split is empty after duplicate removal."
print(f"Hashing {len(all_paths)} images took {time.time() - t0:.0f}s")
""")

md(r"""
### 4b. Optional: your own labelled photos (real photos of known foods, or new classes)

**Real photos are the best way to make the app work on real photos.** Take **your own photos**
(nothing private in the frame) and put them in a folder `smartfood_extra/<class_name>/*.jpg`:

* with an **existing** class name (`potato`, `kiwi`, `apple`…): they are **added to that class**, so
  the model also learns from real scenes (≥ 5 photos per class, ideally 30+). Do this for **as many
  classes as you can**: if only one class has real photos, the model may learn "real photo → potato".
* Checked automatically: exact duplicates are kept once; a picture found in **two classes** (label
  unknown) or also in `real_world_test/` (it would make the test too easy) is removed. Look at the
  printed list. Use **photos** only (no drawings, no text), and only the right food (e.g. no sweet
  potatoes in `potato`).
* with a **new** class name (`milk`, `bread`, `yoghurt`…): a new class is created (≥ 20 photos,
  ideally ~60), then add it to `CLASS_TO_CATEGORY` in `app/labels.py`.

Put the folder in the zip uploaded in **section 2** (it becomes `/content/smartfood_extra`), or in
Google Drive (`MyDrive/smartfood_extra`, after mounting Drive). These photos are independent shots,
so a stratified random split (70/15/15) is used for them. Without the folder, this cell does nothing.
Keep the photos of section 9 **different** from these (other photos, ideally other days/places).
""")
code(r"""
EXTRA_DIR = next((p for p in [EXTRA_UPLOAD_DIR, Path("/content/drive/MyDrive/smartfood_extra")]
                  if p.is_dir()), None)   # EXTRA_UPLOAD_DIR: set in section 2 (uploaded zip)
USE_EXTRA = True   # used only if one of the folders above exists
EXTRA_COUNTS, EXTRA_REMOVED = {}, {"duplicate": 0, "same_image_in_several_classes": 0,
                                   "also_in_real_world_test": 0}
md5_of = lambda p: hashlib.md5(p.read_bytes()).hexdigest()

if USE_EXTRA and EXTRA_DIR is not None:
    print("Your photos:", EXTRA_DIR)
    found = {f.name.lower(): list_images(f)
             for f in sorted(p for p in EXTRA_DIR.iterdir() if p.is_dir() and p.name != "__MACOSX")}
    hashes = {p: md5_of(p) for imgs in found.values() for p in imgs}
    owners = defaultdict(set)
    for cls, imgs in found.items():
        for p in imgs:
            owners[hashes[p]].add(cls)
    test_md5 = {md5_of(p) for p in REAL_DIR.rglob("*") if p.suffix.lower() in IMG_EXT} if REAL_DIR.is_dir() else set()
    for cls, all_imgs in found.items():
        imgs, seen = [], set()
        for p in all_imgs:
            h = hashes[p]
            if len(owners[h]) > 1:      # same picture in two classes: its label is unknown
                EXTRA_REMOVED["same_image_in_several_classes"] += 1
                print(f"  removed {cls}/{p.name}: same image in classes {sorted(owners[h])}")
            elif h in test_md5:          # also a test photo: keep the test of section 9 honest
                EXTRA_REMOVED["also_in_real_world_test"] += 1
                print(f"  removed {cls}/{p.name}: also in real_world_test")
            elif h in seen:
                EXTRA_REMOVED["duplicate"] += 1
            else:
                seen.add(h); imgs.append(p)
        need = 5 if cls in CLASS_TO_IDX else 20
        if len(imgs) < need:
            print(f"Skipping '{cls}': only {len(imgs)} usable images (need >= {need})")
            continue
        if cls not in CLASS_TO_IDX:
            CLASS_TO_IDX[cls] = len(CLASS_NAMES); CLASS_NAMES.append(cls)
        y = CLASS_TO_IDX[cls]
        rng = random.Random(SEED); imgs = imgs[:]; rng.shuffle(imgs)
        n_tr, n_va = int(len(imgs) * 0.7), int(len(imgs) * 0.15)
        splits["train"] += [(p, y) for p in imgs[:n_tr]]
        splits["val"] += [(p, y) for p in imgs[n_tr:n_tr + n_va]]
        splits["test"] += [(p, y) for p in imgs[n_tr + n_va:]]
        EXTRA_COUNTS[cls] = len(imgs)
        print(f"Added '{cls}': {len(imgs)} images")
    print("Removed from your photos:", EXTRA_REMOVED)
else:
    print("No photos of your own used (no smartfood_extra folder).")
NUM_CLASSES = len(CLASS_NAMES)
print("Final classes:", CLASS_NAMES)
""")

# --------------------------------------------------------------------------- #
md("## 5. Class counts and sample images")
code(r"""
counts = pd.DataFrame({name: Counter(CLASS_NAMES[y] for _, y in items)
                       for name, items in splits.items()}).reindex(CLASS_NAMES).fillna(0).astype(int)
counts.loc["TOTAL"] = counts.sum()
display(counts) if "display" in globals() else print(counts)
SPLIT_COUNTS = counts.to_dict()

counts.drop("TOTAL")[["train", "val", "test"]].plot.bar(figsize=(11, 4), title="Images per class and split")
plt.ylabel("images"); plt.tight_layout(); plt.savefig(WORK_DIR / "class_counts.png", dpi=120); plt.show()

train_counts = counts.drop("TOTAL")["train"]
IMBALANCE_RATIO = float(train_counts.max() / max(1, train_counts.min()))
print(f"Imbalance ratio (largest / smallest training class): {IMBALANCE_RATIO:.2f}")
""")
code(r"""
fig, axes = plt.subplots(len(CLASS_NAMES), 6, figsize=(9, 1.6 * len(CLASS_NAMES)))
axes = np.atleast_2d(axes)
for r, cls in enumerate(CLASS_NAMES):
    paths = [p for p, y in splits["train"] if y == CLASS_TO_IDX[cls]]
    for c, p in enumerate(sample(paths, 6, SEED)):
        axes[r, c].imshow(Image.open(p).convert("RGB")); axes[r, c].axis("off")
    axes[r, 0].set_title(cls, fontsize=8, loc="left")
plt.tight_layout(); plt.savefig(WORK_DIR / "samples.png", dpi=100); plt.show()
""")

# --------------------------------------------------------------------------- #
md(r"""
## 6. Data pipeline and models

**Fast pipeline.** Every image is decoded **once** into a `uint8` tensor kept in memory (training
images on the GPU, < 1 GB). Nothing is re-read from disk and no CPU worker is needed during training.

**Why the backgrounds are replaced.** In Fruits-360 every fruit fills the frame on a pure white
studio background. Phone photos are different: the food is smaller, on a plate or a table, often in
dim light. A model trained only on studio images learns shortcuts (e.g. a brown, speckled, potato
on a plate was recognised as a *kiwi*, with a high score). So:

* **Cut-out mask**: the white background of each Fruits-360 image is found once (near-white pixels
  connected to the border, so white parts *inside* a cauliflower or an onion are kept).
* **Training augmentations**, computed **on the GPU** with different random values for every image:
  zoom in **or out** (the food covers 100 % down to ~10 % of the image), random position, horizontal
  flip, rotation ±30°, slight perspective; for 80 % of images the white background is replaced by a
  **random scene** (smooth colour fields, dark or bright) or one of **your background photos**
  (section 2), sometimes with a **plate** under the food; then scene light/colour (brightness ±40 %,
  contrast, saturation, hue), slight blur and sensor noise. The figures below show them.
* **Evaluation transform** (validation, test, **and the Flask app**): `Resize(256) → CenterCrop(224)
  → Normalize(ImageNet mean/std)`. Validation/test images go through **exactly this PIL transform**
  once (a check below proves the tensors are identical). It is saved in `model_config.json` and reused
  as is by the app.
* **Validation/test "new backgrounds"**: a second copy of the validation and test images, placed once
  (fixed seed) in random scenes in the same way. It is a harder stand-in for phone photos, used to
  choose the model, the best epoch and the uncertainty thresholds (section 7). It is still *synthetic*:
  only your phone photos (section 9) measure real-world accuracy.
* Training uses float16 **mixed precision** and the `channels_last` memory format (fast on T4 tensor
  cores). The final numbers (sections 7–8) are computed in **float32**, like the app.
""")
code(r"""
IMG_RESIZE, IMG_CROP = 256, 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
BATCH, EVAL_BATCH = 64, 256
# Training images are kept at this size. Fruits-360 images are 100x100, so nothing is lost.
# Your own photos (4b) are resized to it too: raise it (e.g. 160) to keep more of their detail.
TRAIN_RES = 100
AUGMENT = {
    "zoom": (0.8, 3.0),            # < 1 zooms in; > 1 zooms out (the food covers less of the photo)
    "aspect": (3 / 4, 4 / 3), "hflip": 0.5, "rotation_deg": 30,
    "perspective_p": 0.3, "perspective": 0.15,
    "background_p": 0.8,           # share of images whose white studio background is replaced
    "plate_p": 0.4,                # share of those that get a plate under the food
    "photo_background_p": 0.5,     # share of new backgrounds taken from your photos (if any)
    "brightness": 0.4, "contrast": 0.3, "saturation": 0.3, "hue": 0.03,
    "blur_p": 0.2, "noise_p": 0.3, "noise": 0.04,
}

# Evaluation transform = the Flask app's transform (change both or neither)
eval_tf = transforms.Compose([
    transforms.Resize(IMG_RESIZE),
    transforms.CenterCrop(IMG_CROP),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
eval_resize_crop = transforms.Compose(eval_tf.transforms[:2])   # PIL part of eval_tf

def load_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")

def train_array(path):
    img = load_rgb(path)
    if img.size != (TRAIN_RES, TRAIN_RES):
        img = transforms.functional.center_crop(transforms.functional.resize(img, TRAIN_RES), TRAIN_RES)
    return np.asarray(img)

def eval_array(path):
    return np.asarray(eval_resize_crop(load_rgb(path)))

def build_cache(items, size, to_array):
    # Decode every image once (parallel threads) into one uint8 tensor of shape (N, H, W, 3)
    images = torch.empty((len(items), size, size, 3), dtype=torch.uint8)
    buf = images.numpy()
    def fill(i):
        buf[i] = to_array(items[i][0])
    with ThreadPoolExecutor(N_THREADS) as ex:
        list(ex.map(fill, range(len(items))))
    return images, torch.tensor([y for _, y in items], dtype=torch.long)

def dilate(t):
    # 3x3 maximum filter (= max_pool2d(t, 3, 1, 1)) from shifted copies: fast on GPU and CPU
    p = F.pad(t, (1, 1, 1, 1))
    h = torch.maximum(torch.maximum(p[..., :, :-2], p[..., :, 1:-1]), p[..., :, 2:])
    return torch.maximum(torch.maximum(h[..., :-2, :], h[..., 1:-1, :]), h[..., 2:, :])

@torch.no_grad()
def foreground_masks(images, items, white=0.92):
    # Cut-out mask (uint8, 255 = food) for each image of a uint8 tensor (N, H, W, 3).
    # Background = near-white pixels connected to the image border (flood fill), so white parts
    # INSIDE the food (cauliflower, onion) are kept. Your own photos (4b) are never cut out.
    out = torch.empty(images.shape[:3], dtype=torch.uint8)
    for s in range(0, len(images), 1024):
        x = images[s:s + 1024].to(DEVICE).permute(0, 3, 1, 2).float() / 255
        is_white = (x.min(1, keepdim=True).values > white).float()
        bg = torch.zeros_like(is_white)
        bg[..., 0, :] = 1; bg[..., -1, :] = 1; bg[..., :, 0] = 1; bg[..., :, -1] = 1
        bg *= is_white
        for step in range(4 * x.shape[-1]):
            grown = dilate(bg) * is_white
            if step % 8 == 7 and torch.equal(grown, bg):   # checked every 8 steps (fewer GPU syncs)
                break
            bg = grown
        fg = 1 - dilate(bg)                                          # 1-pixel erosion: no white halo
        fg = F.avg_pool2d(fg, 3, 1, 1, count_include_pad=False)      # soft edge
        fg[fg.mean(dim=(1, 2, 3)) < 0.03] = 1                        # no white background found
        out[s:s + 1024] = (fg[:, 0] * 255).round().to(torch.uint8).cpu()
    own = torch.tensor([not Path(p).is_relative_to(DATA_ROOT) for p, _ in items], dtype=torch.bool)
    out[own] = 255
    return out

t0 = time.time()
TRAIN_X, TRAIN_Y = build_cache(splits["train"], TRAIN_RES, train_array)
VAL_X, VAL_Y = build_cache(splits["val"], IMG_CROP, eval_array)
TEST_X, TEST_Y = build_cache(splits["test"], IMG_CROP, eval_array)
print(f"Decoded {len(TRAIN_Y) + len(VAL_Y) + len(TEST_Y)} images once in {time.time() - t0:.0f}s")

t0 = time.time()
TRAIN_MASK = foreground_masks(TRAIN_X, splits["train"])
VAL_MASK = foreground_masks(VAL_X, splits["val"])
TEST_MASK = foreground_masks(TEST_X, splits["test"])
print(f"Cut-out masks in {time.time() - t0:.0f}s; the food covers on average "
      f"{TRAIN_MASK.float().mean() / 255:.0%} of a training image")
TRAIN_X = torch.cat([TRAIN_X, TRAIN_MASK[..., None]], dim=3).to(DEVICE)   # RGB + mask
TRAIN_Y = TRAIN_Y.to(DEVICE)
del TRAIN_MASK
print(f"  train {tuple(TRAIN_X.shape)} on {TRAIN_X.device} ({TRAIN_X.numel() / 1e9:.2f} GB)")
print(f"  val {tuple(VAL_X.shape)}, test {tuple(TEST_X.shape)} in RAM "
      f"({(VAL_X.numel() + TEST_X.numel()) / 1e9:.2f} GB)")

# Your background photos (section 2), kept as 256x256 crops on the GPU
BG_PHOTOS = None
bg_paths = sorted(p for p in BACKGROUND_DIR.rglob("*") if p.suffix.lower() in IMG_EXT
                  and "__MACOSX" not in p.parts and not p.name.startswith(".")) \
    if BACKGROUND_DIR.is_dir() else []
if bg_paths:
    square = lambda p: np.asarray(transforms.functional.center_crop(
        transforms.functional.resize(load_rgb(p), 256), 256))
    BG_PHOTOS = build_cache([(p, 0) for p in bg_paths], 256, square)[0].to(DEVICE)
print("Background photos used:", len(bg_paths), "(+ synthetic backgrounds)")
""")
code(r"""
MEAN_T = torch.tensor(MEAN, device=DEVICE).view(1, 3, 1, 1)
STD_T = torch.tensor(STD, device=DEVICE).view(1, 3, 1, 1)
_YIQ = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])
YIQ, YIQ_INV = _YIQ.to(DEVICE), torch.linalg.inv(_YIQ).to(DEVICE)

def rand(n, lo, hi):
    return torch.empty(n, device=DEVICE).uniform_(lo, hi)

def log_rand(n, lo, hi):
    return torch.exp(rand(n, math.log(lo), math.log(hi)))

def pixel_grid(out):
    base = (torch.arange(out, device=DEVICE, dtype=torch.float32) * 2 + 1) / out - 1   # pixel centres
    return base.view(1, 1, out), base.view(1, out, 1)

def random_backgrounds(n, size, a=AUGMENT):
    # Smooth random colour fields (table, wall, cloth, shadows): grey to colourful, dark to bright.
    # Everything is computed for all n images and chosen with torch.where: no GPU->CPU sync.
    v = lambda t: t.view(n, 1, 1)
    v4 = lambda t: t.view(n, 1, 1, 1)
    bg = torch.rand(n, 3, 1, 1, device=DEVICE).expand(n, 3, size, size)
    for k, amp in ((2, 0.6), (5, 0.35), (12, 0.2), (40, 0.1)):
        noise = torch.rand(n, 3, k, k, device=DEVICE) - 0.5
        bg = bg + amp * v4(rand(n, 0, 1)) * F.interpolate(noise, size=(size, size), mode="bilinear",
                                                           align_corners=False)
    grey = bg.mean(1, keepdim=True)
    bg = ((grey + (bg - grey) * v4(rand(n, 0, 1))) * v4(rand(n, 0.3, 1.1))).clamp(0, 1)
    if BG_PHOTOS is not None:      # your own background photos: random crop (40-100 % of the side) + flip
        photos = BG_PHOTOS[torch.randint(len(BG_PHOTOS), (n,), device=DEVICE)]
        photos = photos.permute(0, 3, 1, 2).float() / 255
        s = rand(n, 0.4, 1.0)
        flip = torch.where(torch.rand(n, device=DEVICE) < 0.5, -1.0, 1.0)
        u0, v0 = pixel_grid(size)
        gx, gy = torch.broadcast_tensors(u0 * v(s * flip) + v(rand(n, -1, 1) * (1 - s)),
                                         v0 * v(s) + v(rand(n, -1, 1) * (1 - s)))
        crops = F.grid_sample(photos, torch.stack((gx, gy), dim=-1), mode="bilinear",
                              padding_mode="border", align_corners=False)
        bg = torch.where(v4(torch.rand(n, device=DEVICE) < a["photo_background_p"]), crops, bg)
    return bg

def gpu_augment(x, a=AUGMENT, out=IMG_CROP):
    # x: (N, 4, H, W) in [0, 1] on DEVICE = RGB + cut-out mask. Returns (N, 3, out, out) RGB in [0, 1].
    # Every image gets its own random values.
    n = x.shape[0]
    v = lambda t: t.view(n, 1, 1)
    v4 = lambda t: t.view(n, 1, 1, 1)
    # 1. Which images get a new background (the others keep their white studio background)
    new_bg = torch.rand(n, device=DEVICE) < a["background_p"]
    alpha = torch.where(v4(new_bg), x[:, 3:], torch.ones_like(x[:, 3:]))
    src = torch.cat([x[:, :3] * alpha, alpha], 1)            # premultiplied colour + alpha
    # 2. Geometry in ONE resampling step: zoom in/out, aspect, flip, rotation, perspective.
    #    Window half-size w, h in source coordinates ([-1, 1] = whole image); outside the image alpha = 0.
    zoom, asp = log_rand(n, *a["zoom"]), log_rand(n, *a["aspect"]).sqrt()
    w, h = zoom * asp, zoom / asp
    cx, cy = rand(n, -1, 1) * (w - 1).abs(), rand(n, -1, 1) * (h - 1).abs()
    flip = torch.where(torch.rand(n, device=DEVICE) < a["hflip"], -1.0, 1.0)
    ang = rand(n, -a["rotation_deg"], a["rotation_deg"]) * math.pi / 180
    on = (torch.rand(n, device=DEVICE) < a["perspective_p"]).float()
    px = rand(n, -a["perspective"], a["perspective"]) * on
    py = rand(n, -a["perspective"], a["perspective"]) * on
    u0, v0 = pixel_grid(out)
    d = 1 + v(px) * u0 + v(py) * v0
    u1, v1 = u0 / d * v(w * flip), v0 / d * v(h)
    cos, sin = torch.cos(ang), torch.sin(ang)
    grid = torch.stack((v(cos) * u1 - v(sin) * v1 + v(cx), v(sin) * u1 + v(cos) * v1 + v(cy)), dim=-1)
    fg = F.grid_sample(src, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    # 3. Background: white (as in Fruits-360) or a new scene, sometimes with a plate under the food.
    #    The scene is computed for every image and chosen with torch.where (no GPU->CPU sync).
    scene = random_backgrounds(n, out, a)
    fu = -(cos * cx + sin * cy) / (w * flip)                  # centre of the food in the output
    fv = -(-sin * cx + cos * cy) / h
    r, e = rand(n, 1.1, 1.7) / zoom, rand(n, 1.0, 1.35)       # plate radius, ellipse (seen at an angle)
    dist = (((u0 - v(fu)) / v(r * e)) ** 2 + ((v0 - v(fv)) / v(r / e)) ** 2).sqrt()
    plate = ((1 - dist) / 0.03).clamp(0, 1).unsqueeze(1)
    plate = plate * v4((torch.rand(n, device=DEVICE) < a["plate_p"]).float())
    colour = v4(rand(n, 0.65, 1.0)) * (1 + 0.06 * (torch.rand(n, 3, 1, 1, device=DEVICE) - 0.5))
    scene = scene * (1 - plate) + colour.clamp(0, 1) * plate
    bg = torch.where(v4(new_bg), scene, torch.ones_like(scene))
    img = fg[:, :3] + bg * (1 - fg[:, 3:])
    # 4. Light and colour of the whole scene (same formulas as torchvision's ColorJitter;
    #    hue = rotation of the YIQ colour plane)
    factor = lambda s: v4(rand(n, 1 - s, 1 + s))
    gray = lambda t: 0.299 * t[:, :1] + 0.587 * t[:, 1:2] + 0.114 * t[:, 2:]
    img = (img * factor(a["brightness"])).clamp(0, 1)
    m = gray(img).mean(dim=(2, 3), keepdim=True)
    img = ((img - m) * factor(a["contrast"]) + m).clamp(0, 1)
    g = gray(img)
    img = ((img - g) * factor(a["saturation"]) + g).clamp(0, 1)
    phi = rand(n, -a["hue"], a["hue"]) * 2 * math.pi
    rot = torch.zeros(n, 3, 3, device=DEVICE)
    rot[:, 0, 0] = 1
    rot[:, 1, 1], rot[:, 1, 2] = torch.cos(phi), -torch.sin(phi)
    rot[:, 2, 1], rot[:, 2, 2] = torch.sin(phi), torch.cos(phi)
    img = torch.einsum("nij,njhw->nihw", YIQ_INV @ rot @ YIQ, img)
    # 5. Camera: slight blur and sensor noise for some images
    blur = F.avg_pool2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), 3, 1)
    img = torch.where(v4(torch.rand(n, device=DEVICE) < a["blur_p"]), blur, img)
    sigma = v4(rand(n, 0, a["noise"]) * (torch.rand(n, device=DEVICE) < a["noise_p"]).float())
    return (img + sigma * torch.randn_like(img)).clamp(0, 1)

@torch.no_grad()
def scene_copies(images, masks, seed):
    # Validation/test images placed ONCE in random scenes (fixed seed), same recipe as training
    torch.manual_seed(seed)
    a = {**AUGMENT, "background_p": 1.0}
    out = torch.empty_like(images)
    for s in range(0, len(images), EVAL_BATCH):
        x = torch.cat([images[s:s + EVAL_BATCH], masks[s:s + EVAL_BATCH, ..., None]], dim=3)
        x = gpu_augment(x.to(DEVICE).permute(0, 3, 1, 2).float() / 255, a=a)
        out[s:s + EVAL_BATCH] = (x * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu()
    return out

VAL_BG = scene_copies(VAL_X, VAL_MASK, SEED + 10)
TEST_BG = scene_copies(TEST_X, TEST_MASK, SEED + 20)
del VAL_MASK, TEST_MASK
set_seed()

class TensorLoader:
    # Mini-batches from an in-memory uint8 tensor (N, H, W, C): normalised, on DEVICE, channels_last.
    # train=True: new random order every epoch + GPU augmentation (C = 4: RGB + cut-out mask).
    # Otherwise: fixed order, no augmentation (C = 3).
    def __init__(self, images, labels, batch_size, train=False):
        self.images, self.labels, self.batch_size, self.train = images, labels, batch_size, train
    def __len__(self):
        return math.ceil(len(self.labels) / self.batch_size)
    def __iter__(self):
        n = len(self.labels)
        order = torch.randperm(n, device=self.images.device) if self.train else None
        for i in range(0, n, self.batch_size):
            sel = order[i:i + self.batch_size] if self.train else slice(i, i + self.batch_size)
            x = self.images[sel].to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
            if self.train:
                x = gpu_augment(x)
            x = ((x - MEAN_T) / STD_T).contiguous(memory_format=torch.channels_last)
            yield x, self.labels[sel].to(DEVICE, non_blocking=True)

loaders = {"train": TensorLoader(TRAIN_X, TRAIN_Y, BATCH, train=True),
           "val": TensorLoader(VAL_X, VAL_Y, EVAL_BATCH),
           "val_bg": TensorLoader(VAL_BG, VAL_Y, EVAL_BATCH),
           "test": TensorLoader(TEST_X, TEST_Y, EVAL_BATCH),
           "test_bg": TensorLoader(TEST_BG, TEST_Y, EVAL_BATCH)}

# Check: the cached evaluation images give exactly the tensors of eval_tf (= the Flask app)
x, _ = next(iter(loaders["val"]))
for i in range(min(8, len(x))):
    ref = eval_tf(load_rgb(splits["val"][i][0])).to(DEVICE)
    assert torch.allclose(x[i], ref, atol=1e-5), "cached validation image differs from eval_tf"
print("Check OK: cached validation images are identical to eval_tf (the app's preprocessing).")

# Class weights only if the training set is clearly imbalanced
if IMBALANCE_RATIO > 1.5:
    freq = np.bincount([y for _, y in splits["train"]], minlength=NUM_CLASSES)
    CLASS_WEIGHTS = torch.tensor(freq.sum() / (NUM_CLASSES * np.maximum(freq, 1)), dtype=torch.float)
    print("Using class weights:", CLASS_WEIGHTS.numpy().round(2))
else:
    CLASS_WEIGHTS = None
    print("Classes are balanced enough: no class weights.")
""")
code(r"""
# Look at one augmented training batch and at the "new backgrounds" validation copy (figures for the report)
def show_batch(loader, title, fname, seed=SEED):
    torch.manual_seed(seed)
    x, y = next(iter(loader))
    imgs = (x.float() * STD_T + MEAN_T).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
    fig, axes = plt.subplots(3, 8, figsize=(14, 5.8))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, img, label in zip(axes.ravel(), imgs, y.tolist()):
        ax.imshow(img); ax.set_title(CLASS_NAMES[label], fontsize=8)
    fig.suptitle(title)
    plt.tight_layout(); plt.savefig(WORK_DIR / fname, dpi=100); plt.show()

show_batch(loaders["train"], "Training images after GPU augmentation", "augmentations.png")
order = torch.randperm(len(VAL_Y), generator=torch.Generator().manual_seed(SEED))[:24]
show_batch(TensorLoader(VAL_BG[order], VAL_Y[order], 24),
           "Validation images on new backgrounds (model selection + thresholds)", "validation_backgrounds.png")
set_seed()
""")
code(r"""
# Identical to build_model() in app/services/food_classifier.py (keep both in sync)
def build_model(architecture, num_classes, pretrained=False):
    if architecture == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif architecture == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    elif architecture == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        raise ValueError(architecture)
    return m

class BaselineCNN(nn.Module):
    # Small CNN trained from scratch: shows what transfer learning adds.
    def __init__(self, num_classes):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(128, num_classes))
    def forward(self, x):
        return self.head(self.features(x))

def set_trainable(model, architecture, stage):
    # stage 1: only the new head; stage 2: head + last feature blocks
    for p in model.parameters():
        p.requires_grad = False
    if architecture == "resnet18":
        head, last = model.fc, [model.layer4]
    else:
        head, last = model.classifier, list(model.features[-3:])
    for p in head.parameters():
        p.requires_grad = True
    if stage == 2:
        for block in last:
            for p in block.parameters():
                p.requires_grad = True

def count_params(model):
    return sum(p.numel() for p in model.parameters())
""")
code(r"""
def autocast(enabled=True):
    # float16 mixed precision on the GPU; does nothing on CPU or when enabled=False
    return torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP and enabled)

@torch.no_grad()
def predict_loader(model, loader, amp=False):
    # amp=False (float32, like the app) for the reported numbers; amp=True for per-epoch validation
    model.eval()
    all_probs, all_y = [], []
    for x, y in loader:
        with autocast(amp):
            logits = model(x)
        all_probs.append(torch.softmax(logits.float(), 1).cpu())
        all_y.append(y.cpu())
    return torch.cat(all_probs).numpy(), torch.cat(all_y).numpy()

def evaluate(model, loader, criterion, amp=False):
    probs, y = predict_loader(model, loader, amp)
    loss = float(criterion(torch.log(torch.tensor(probs).clamp_min(1e-9)), torch.tensor(y)).item()) \
        if isinstance(criterion, nn.NLLLoss) else None
    pred = probs.argmax(1)
    _, _, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {"acc": accuracy_score(y, pred), "macro_f1": f1, "loss": loss}

def fit(model, name, epochs, lr, patience=3, weight_decay=1e-4):
    # AdamW + cosine LR. Early stopping + best checkpoint on the macro-F1 of the validation images
    # on NEW BACKGROUNDS (closer to phone photos than the white studio images, which are ~99 % right).
    model.to(DEVICE, memory_format=torch.channels_last)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=DEVICE.type == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=USE_AMP)
    w = CLASS_WEIGHTS.to(DEVICE) if CLASS_WEIGHTS is not None else None
    ce = nn.CrossEntropyLoss(weight=w)
    nll = nn.NLLLoss()
    ckpt = WORK_DIR / f"{name}_best.pth"
    best, bad, hist, t_start = -1.0, 0, [], time.time()
    for epoch in range(1, epochs + 1):
        model.train(); t0 = time.time(); n = 0
        total = torch.zeros((), device=DEVICE)   # summed on the GPU: no CPU/GPU sync at every step
        for x, y in loaders["train"]:
            opt.zero_grad(set_to_none=True)
            with autocast():
                loss = ce(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.detach().float() * len(y); n += len(y)
        sched.step()
        val = evaluate(model, loaders["val"], nll, amp=True)
        vbg = evaluate(model, loaders["val_bg"], nll, amp=True)
        row = {"model": name, "epoch": epoch, "train_loss": total.item() / n,
               "val_loss": val["loss"], "val_acc": val["acc"], "val_macro_f1": val["macro_f1"],
               "valbg_loss": vbg["loss"], "valbg_acc": vbg["acc"], "valbg_macro_f1": vbg["macro_f1"],
               "seconds": time.time() - t0}
        hist.append(row)
        print(f"[{name}] epoch {epoch}/{epochs}  train_loss={row['train_loss']:.4f}  "
              f"val_acc={row['val_acc']:.4f}  val_F1={row['val_macro_f1']:.4f}  |  new backgrounds: "
              f"loss={row['valbg_loss']:.4f}  acc={row['valbg_acc']:.4f}  F1={row['valbg_macro_f1']:.4f}  "
              f"({row['seconds']:.0f}s)")
        if vbg["macro_f1"] > best + 1e-4:
            best, bad = vbg["macro_f1"], 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= patience:
                print(f"Early stopping (no improvement for {patience} epochs).")
                break
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    print(f"[{name}] done in {(time.time() - t_start) / 60:.1f} min "
          f"(best F1 on new backgrounds = {best:.4f})")
    return hist

HISTORY = []
E = (lambda full, quick: quick if QUICK_TEST else full)
""")

md("### 6a. Baseline: small CNN from scratch")
code(r"""
set_seed()
baseline = BaselineCNN(NUM_CLASSES)
HISTORY += fit(baseline, "baseline_cnn", epochs=E(8, 1), lr=1e-3)
""")

md(r"""
### 6b. EfficientNet-B0 (primary candidate)
Stage 1 trains only the new classifier head on top of ImageNet features. Stage 2 also fine-tunes the
last feature blocks with a smaller learning rate.
""")
code(r"""
set_seed()
effnet = build_model("efficientnet_b0", NUM_CLASSES, pretrained=PRETRAINED)
set_trainable(effnet, "efficientnet_b0", stage=1)
HISTORY += fit(effnet, "efficientnet_b0_stage1", epochs=E(5, 1), lr=1e-3)
set_trainable(effnet, "efficientnet_b0", stage=2)
HISTORY += fit(effnet, "efficientnet_b0", epochs=E(12, 1), lr=2e-4, patience=4)
""")

md("### 6c. MobileNetV3-Small (lightweight alternative)")
code(r"""
set_seed()
mobilenet = build_model("mobilenet_v3_small", NUM_CLASSES, pretrained=PRETRAINED)
set_trainable(mobilenet, "mobilenet_v3_small", stage=1)
HISTORY += fit(mobilenet, "mobilenet_v3_small_stage1", epochs=E(5, 1), lr=1e-3)
set_trainable(mobilenet, "mobilenet_v3_small", stage=2)
HISTORY += fit(mobilenet, "mobilenet_v3_small", epochs=E(12, 1), lr=3e-4, patience=4)
""")
code(r"""
hist = pd.DataFrame(HISTORY)
hist.to_csv(WORK_DIR / "training_history.csv", index=False)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for name, h in hist.groupby("model", sort=False):
    axes[0].plot(h["epoch"], h["train_loss"], "--", label=f"{name} train")
    axes[0].plot(h["epoch"], h["valbg_loss"], label=f"{name} val (new backgrounds)")
    axes[1].plot(h["epoch"], h["val_macro_f1"], marker="o", label=name)
    axes[2].plot(h["epoch"], h["valbg_macro_f1"], marker="o", label=name)
for ax, t in zip(axes, ["Loss", "Validation macro-F1 (original images)",
                        "Validation macro-F1 (new backgrounds)"]):
    ax.set_title(t); ax.set_xlabel("epoch"); ax.grid(alpha=.3)
axes[0].legend(fontsize=7); axes[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig(WORK_DIR / "training_curves.png", dpi=120); plt.show()
""")

# --------------------------------------------------------------------------- #
md(r"""
## 7. Model selection (validation only) and uncertainty thresholds

The candidates are compared on the **validation** set (original images **and** the copy on new
backgrounds), plus model size and CPU latency (the Flask app runs on CPU). The model and the
thresholds are chosen on the **new backgrounds** copy: on the white studio images every model is
~99 % right, so they cannot tell which model copes best with real scenes (with studio images only,
the threshold came out at 0.3 and the app almost never warned). The test set is **not** used here.
""")
code(r"""
def cpu_latency_ms(model, runs=30):
    m = model.to("cpu", memory_format=torch.contiguous_format).eval()   # same layout as in the app
    x = torch.randn(1, 3, IMG_CROP, IMG_CROP)
    with torch.inference_mode():
        for _ in range(5): m(x)
        t0 = time.perf_counter()
        for _ in range(runs): m(x)
    ms = (time.perf_counter() - t0) / runs * 1000
    m.to(DEVICE, memory_format=torch.channels_last)
    return ms

def file_size_mb(model, name):
    path = WORK_DIR / f"_{name}_size.pth"
    torch.save(model.state_dict(), path)
    size = path.stat().st_size / 1e6; path.unlink()
    return size

nll = nn.NLLLoss()
CANDIDATES = {"baseline_cnn": (baseline, None),
              "efficientnet_b0": (effnet, "efficientnet_b0"),
              "mobilenet_v3_small": (mobilenet, "mobilenet_v3_small")}
rows = []
for name, (m, arch) in CANDIDATES.items():
    v = evaluate(m.to(DEVICE), loaders["val"], nll)
    vb = evaluate(m, loaders["val_bg"], nll)
    rows.append({"model": name, "val_acc": v["acc"], "val_macro_f1": v["macro_f1"],
                 "valbg_acc": vb["acc"], "valbg_macro_f1": vb["macro_f1"],
                 "params_M": count_params(m) / 1e6, "size_MB": file_size_mb(m, name),
                 "cpu_latency_ms": cpu_latency_ms(m), "deployable": arch is not None})
COMPARISON = pd.DataFrame(rows).round(4)
print(COMPARISON.to_string(index=False))

# Rule: best macro-F1 on the validation images on NEW BACKGROUNDS among deployable models;
# if two are within 0.5 point, prefer the faster one on CPU.
dep = COMPARISON[COMPARISON.deployable].sort_values("valbg_macro_f1", ascending=False)
best_row = dep.iloc[0]
close = dep[dep.valbg_macro_f1 >= best_row.valbg_macro_f1 - 0.005]
SELECTED = close.sort_values("cpu_latency_ms").iloc[0]["model"]
print("\nSelected model:", SELECTED)
model = CANDIDATES[SELECTED][0].to(DEVICE).eval()
""")
code(r"""
# Thresholds for "uncertain" predictions, chosen on the validation images on NEW BACKGROUNDS.
# A prediction is accepted only if top score >= MIN_TOP_SCORE and (top1 - top2) >= MIN_MARGIN.
# Note: softmax scores are NOT calibrated probabilities; these are just decision thresholds.
val_probs, val_y = predict_loader(model, loaders["val_bg"])
srt = np.sort(val_probs, 1)
top, margin = srt[:, -1], srt[:, -1] - srt[:, -2]
correct = val_probs.argmax(1) == val_y

TARGET_ACC = 0.95       # wanted accuracy of the predictions that are NOT flagged as uncertain
MIN_MARGIN = 0.15
table = []
for t in np.round(np.arange(0.30, 0.96, 0.05), 2):
    keep = (top >= t) & (margin >= MIN_MARGIN)
    table.append({"min_top_score": float(t), "coverage": float(keep.mean()),
                  "accuracy_when_accepted": float(correct[keep].mean()) if keep.sum() else np.nan})
table = pd.DataFrame(table)
print(table.round(3).to_string(index=False))
ok = table[table.accuracy_when_accepted >= TARGET_ACC]
if len(ok):
    chosen = float(ok.iloc[0].min_top_score)       # lowest threshold that reaches the target
else:
    usable = table[table.coverage >= 0.5]
    chosen = float(usable.loc[usable.accuracy_when_accepted.idxmax()].min_top_score) if len(usable) else 0.5
    print(f"WARNING: {TARGET_ACC:.0%} is never reached; using the most accurate threshold "
          "that still accepts at least half of the images.")
keep = (top >= chosen) & (margin >= MIN_MARGIN)
THRESHOLDS = {"min_top_score": chosen, "min_margin": MIN_MARGIN}
THRESHOLD_STATS = {"selection_set": "validation images on new backgrounds",
                   "val_coverage": float(keep.mean()),
                   "val_accuracy_when_accepted": float(correct[keep].mean()) if keep.sum() else None,
                   "val_accuracy_when_flagged": float(correct[~keep].mean()) if (~keep).sum() else None}
print("\nThresholds:", THRESHOLDS)
print("On validation (new backgrounds):", THRESHOLD_STATS)
print("These backgrounds are synthetic: check the thresholds again on phone photos (section 9).")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 8. Final evaluation on the held-out test set (run once)

Run this cell **once**, after the model and thresholds are fixed. If you change the model
after looking at these numbers, the test set is no longer an unbiased estimate: report it.
""")
code(r"""
def test_metrics(probs, y):
    pred = probs.argmax(1)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    s = np.sort(probs, 1)
    flag = (s[:, -1] < THRESHOLDS["min_top_score"]) | (s[:, -1] - s[:, -2] < THRESHOLDS["min_margin"])
    return {"accuracy": accuracy_score(y, pred), "macro_precision": p, "macro_recall": r,
            "macro_f1": f1, "n_images": int(len(y)), "flagged_uncertain_rate": float(flag.mean()),
            "accuracy_when_not_flagged": float((pred[~flag] == y[~flag]).mean()) if (~flag).any() else None}

def plot_confusion(y, pred, title, fname):
    cm = confusion_matrix(y, pred, labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(0.6 * NUM_CLASSES + 3, 0.6 * NUM_CLASSES + 2))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, xticks_rotation=60, colorbar=False)
    ax.set_title(title)
    plt.tight_layout(); plt.savefig(WORK_DIR / fname, dpi=130); plt.show()

show = lambda d: print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()}, indent=2))

# a) Original test images (white studio background)
test_probs, test_y = predict_loader(model, loaders["test"])
test_pred = test_probs.argmax(1)
TEST_METRICS = test_metrics(test_probs, test_y)
print("Test, original images:"); show(TEST_METRICS)
report = classification_report(test_y, test_pred, labels=list(range(NUM_CLASSES)),
                               target_names=CLASS_NAMES, zero_division=0, output_dict=True)
PER_CLASS = pd.DataFrame(report).T.loc[CLASS_NAMES, ["precision", "recall", "f1-score", "support"]].round(4)
print(PER_CLASS.to_string())
plot_confusion(test_y, test_pred, f"Test confusion matrix ({SELECTED})", "confusion_matrix.png")

# b) The same test images on new backgrounds (synthetic stand-in for phone photos)
test_bg_probs, _ = predict_loader(model, loaders["test_bg"])
test_bg_pred = test_bg_probs.argmax(1)
TEST_METRICS_BG = test_metrics(test_bg_probs, test_y)
print("\nTest, same images on new backgrounds:"); show(TEST_METRICS_BG)
report = classification_report(test_y, test_bg_pred, labels=list(range(NUM_CLASSES)),
                               target_names=CLASS_NAMES, zero_division=0, output_dict=True)
PER_CLASS_BG = pd.DataFrame(report).T.loc[CLASS_NAMES, ["precision", "recall", "f1-score", "support"]].round(4)
print(PER_CLASS_BG.to_string())
plot_confusion(test_y, test_bg_pred, f"Test confusion matrix, new backgrounds ({SELECTED})",
               "confusion_matrix_backgrounds.png")

LATENCY = {"cpu_ms_per_image": cpu_latency_ms(model)}
if DEVICE.type == "cuda":
    x = torch.randn(1, 3, IMG_CROP, IMG_CROP, device=DEVICE)
    with torch.inference_mode():
        for _ in range(10): model(x)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(50): model(x)
        torch.cuda.synchronize()
    LATENCY["gpu_ms_per_image"] = (time.perf_counter() - t0) / 50 * 1000
LATENCY["model_file_MB"] = file_size_mb(model, SELECTED)
print(LATENCY)
""")
code(r"""
# Correct predictions and failure cases (for the report)
def show_examples(indices, title, fname, probs, preds, get_image, n=12):
    idx = list(indices)[:n]
    if not idx:
        print(f"No examples for: {title}"); return
    cols = 6; rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.6))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes: ax.axis("off")
    for ax, i in zip(axes, idx):
        y = test_y[i]
        ax.imshow(get_image(i))
        ax.set_title(f"true: {CLASS_NAMES[y]}\npred: {CLASS_NAMES[preds[i]]} ({probs[i].max():.2f})",
                     fontsize=7, color="green" if preds[i] == y else "red")
    fig.suptitle(title); plt.tight_layout(); plt.savefig(WORK_DIR / fname, dpi=110); plt.show()

original = lambda i: Image.open(splits["test"][i][0]).convert("RGB")
on_background = lambda i: TEST_BG[i].numpy()
rng = np.random.default_rng(SEED)
wrong = np.where(test_pred != test_y)[0]
right = rng.permutation(np.where(test_pred == test_y)[0])
show_examples(right, "Correct predictions (random sample)", "examples_correct.png",
              test_probs, test_pred, original)
show_examples(wrong, f"Errors ({len(wrong)} in total)", "examples_errors.png",
              test_probs, test_pred, original)
wrong_bg = rng.permutation(np.where(test_bg_pred != test_y)[0])
show_examples(wrong_bg, f"Errors on new backgrounds ({len(wrong_bg)} in total, random sample)",
              "examples_errors_backgrounds.png", test_bg_probs, test_bg_pred, on_background)
""")

# --------------------------------------------------------------------------- #
md(r"""
## 9. Real-world test with your own phone photos

The dataset images are clean (single fruit, white background). Real photos are not. This test is
the most honest measure of what the app will do.

1. Take **varied** photos with your phone: different light, backgrounds, angles, several fruits
   together, plastic bags… (no people, nothing private in the frame).
2. Organise them as `real_world_test/<class_name>/photo.jpg` using the class names printed above.
   Optionally add `real_world_test/unknown/` with foods the model does **not** know (to see whether
   they are flagged as uncertain).
3. Zip the folder and upload it in the upload box of **section 2** (or point `REAL_DIR` to a Drive
   folder). If you skipped it, run that cell again now, then this one.
""")
code(r"""
REAL_WORLD = None
rows = []
if REAL_DIR.is_dir():
    for folder in sorted(p for p in REAL_DIR.iterdir() if p.is_dir() and p.name != "__MACOSX"):
        for path in list_images(folder):
            with Image.open(path) as im:
                img = ImageOps.exif_transpose(im).convert("RGB")
            with torch.inference_mode():
                prob = torch.softmax(model(eval_tf(img).unsqueeze(0).to(DEVICE)), 1)[0].cpu().numpy()
            s = np.sort(prob)
            unsure = s[-1] < THRESHOLDS["min_top_score"] or s[-1] - s[-2] < THRESHOLDS["min_margin"]
            rows.append({"file": path.name, "true": folder.name.lower(),
                         "pred": CLASS_NAMES[prob.argmax()], "score": float(s[-1]), "uncertain": unsure})
if rows:
    rw = pd.DataFrame(rows)
    known = rw[rw.true.isin(CLASS_NAMES)]
    unknown = rw[~rw.true.isin(CLASS_NAMES)]
    REAL_WORLD = {"n_known": int(len(known)), "n_unknown": int(len(unknown))}
    if len(known):
        REAL_WORLD["accuracy_all"] = float((known.true == known.pred).mean())
        acc_kept = known[~known.uncertain]
        REAL_WORLD["flagged_uncertain_rate"] = float(known.uncertain.mean())
        REAL_WORLD["accuracy_when_not_flagged"] = float((acc_kept.true == acc_kept.pred).mean()) if len(acc_kept) else None
    if len(unknown):
        REAL_WORLD["unknown_flagged_rate"] = float(unknown.uncertain.mean())
    print(json.dumps(REAL_WORLD, indent=2))
    print(rw.to_string(index=False))
    rw.to_csv(WORK_DIR / "real_world_results.csv", index=False)
else:
    print(f"No photos found in {REAL_DIR}/<class_name>/: skipped. Do this before the final report.")
""")

# --------------------------------------------------------------------------- #
md(r"""
## 10. Export the artifacts for the Flask app

Creates `smartfood_model_artifacts.zip` containing:
`model.pth` (weights), `class_names.json`, `model_config.json` (architecture, preprocessing,
thresholds, version) and `training_report.json` (all measured numbers for the report).
Unzip it into the project folder `ml/artifacts/`.
""")
code(r"""
EXPORT = WORK_DIR / "artifacts"
EXPORT.mkdir(exist_ok=True)
model_cpu = model.to("cpu", memory_format=torch.contiguous_format).eval()   # standard layout for the app
torch.save(model_cpu.state_dict(), EXPORT / "model.pth")
weights_hash = hashlib.sha256((EXPORT / "model.pth").read_bytes()).hexdigest()[:8]
MODEL_VERSION = f"{SELECTED}-{datetime.now(timezone.utc):%Y%m%d}-{weights_hash}"

(EXPORT / "class_names.json").write_text(json.dumps(CLASS_NAMES, indent=2))
config = {
    "model_version": MODEL_VERSION,
    "architecture": SELECTED,
    "num_classes": NUM_CLASSES,
    "preprocessing": {"resize": IMG_RESIZE, "crop": IMG_CROP, "mean": MEAN, "std": STD},
    "thresholds": THRESHOLDS,
    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
(EXPORT / "model_config.json").write_text(json.dumps(config, indent=2))

def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return round(float(o), 6)
    if isinstance(o, np.integer): return int(o)
    return o

report_json = {
    "model_version": MODEL_VERSION, "environment": ENV, "dataset": DATASET_INFO,
    "class_mapping": {c: class_folders.get(c, ["(own photos)"]) for c in CLASS_NAMES},
    "split_method": "official Test folder = test; last 15% of frames per Training folder = val; "
                    "exact copies and (if <30% of the split) same-16x16-phash images removed from val/test",
    "duplicates_removed": DUPLICATES_REMOVED, "split_counts": SPLIT_COUNTS,
    "quick_test": QUICK_TEST, "seed": SEED,
    "training_settings": {"batch": BATCH, "train_image_size": TRAIN_RES, "input_size": IMG_CROP,
                          "augmentation": AUGMENT, "augmentation_device": str(DEVICE),
                          "background_photos": len(bg_paths), "own_photos_per_class": EXTRA_COUNTS,
                          "own_photos_removed": EXTRA_REMOVED,
                          "mixed_precision_fp16": USE_AMP, "cudnn_deterministic": DETERMINISTIC},
    "selection_set": "validation images placed once (fixed seed) on new backgrounds",
    "model_comparison_on_validation": COMPARISON.to_dict(orient="records"),
    "selected_model": SELECTED, "thresholds": THRESHOLDS, "threshold_stats_val": THRESHOLD_STATS,
    "test_metrics": TEST_METRICS, "per_class_test": PER_CLASS.to_dict(orient="index"),
    "test_metrics_new_backgrounds": TEST_METRICS_BG,
    "per_class_test_new_backgrounds": PER_CLASS_BG.to_dict(orient="index"),
    "latency": LATENCY, "real_world_test": REAL_WORLD,
    "total_runtime_minutes": (time.time() - RUN_T0) / 60,
}
(EXPORT / "training_report.json").write_text(json.dumps(clean(report_json), indent=2))
for f in ["training_curves.png", "confusion_matrix.png", "confusion_matrix_backgrounds.png",
          "class_counts.png", "augmentations.png", "validation_backgrounds.png",
          "examples_errors.png", "examples_correct.png", "examples_errors_backgrounds.png",
          "training_history.csv", "real_world_results.csv"]:
    if (WORK_DIR / f).exists():
        shutil.copy(WORK_DIR / f, EXPORT / f)

zip_path = shutil.make_archive(str(WORK_DIR / "smartfood_model_artifacts"), "zip", EXPORT)
print(f"Total run time: {(time.time() - RUN_T0) / 60:.1f} min")
print("Model version:", MODEL_VERSION)
print("Created:", zip_path, f"({Path(zip_path).stat().st_size / 1e6:.1f} MB)")
""")
code(r"""
# Sanity check: reload EXACTLY like the Flask app (weights=None + same transform)
cfg = json.loads((EXPORT / "model_config.json").read_text())
names = json.loads((EXPORT / "class_names.json").read_text())
reloaded = build_model(cfg["architecture"], len(names), pretrained=False)
reloaded.load_state_dict(torch.load(EXPORT / "model.pth", map_location="cpu", weights_only=True))
reloaded.eval()
app_tf = transforms.Compose([transforms.Resize(cfg["preprocessing"]["resize"]),
                             transforms.CenterCrop(cfg["preprocessing"]["crop"]),
                             transforms.ToTensor(),
                             transforms.Normalize(cfg["preprocessing"]["mean"], cfg["preprocessing"]["std"])])
same = 0
check = splits["test"][:20]
for path, y in check:
    img = Image.open(path).convert("RGB")
    with torch.inference_mode():
        a = reloaded(app_tf(img).unsqueeze(0)).argmax(1).item()
        b = model_cpu(eval_tf(img).unsqueeze(0)).argmax(1).item()
    same += a == b
print(f"Reloaded model agrees with the trained model on {same}/{len(check)} images")
assert same == len(check), "Export problem: predictions differ after reloading"

if IN_COLAB:
    from google.colab import files
    files.download(zip_path)
""")
md(r"""
### Next steps
1. Unzip `smartfood_model_artifacts.zip` into `smartfood-ai/ml/artifacts/`.
2. Restart Flask: the *Add food* page now shows predictions.
3. Copy the numbers from `training_report.json` and the figures into the report
   (`docs/report_outline.md`, chapter 6).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": []},
                  "kernelspec": {"display_name": "Python 3", "name": "python3"},
                  "language_info": {"name": "python"}}
out = Path(__file__).with_name("smartfood_training.ipynb")
nbf.write(nb, out)
print("Wrote", out)
