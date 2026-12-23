"""
Downloads 560 real outdoor field leaf images (140 per class x 4 crisp symptom classes)
from IIT Gandhinagar's open-source PlantDoc dataset (CC-BY-4.0).
"""
import io
import os
import random
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
import requests
from PIL import Image

DATASET_DIR = "leaf_dataset"
PER_CLASS_TARGET = 140
REPO = "pratikkayal/PlantDoc-Dataset"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")

CLASS_MAP = {
    "Healthy_Foliage": [
        "Apple leaf", "Bell_pepper leaf", "Blueberry leaf", "Cherry leaf",
        "Peach leaf", "Raspberry leaf", "Soyabean leaf", "Strawberry leaf",
        "Tomato leaf", "grape leaf",
    ],
    "Spot_Blight_Necrosis": [
        "Corn leaf blight", "Potato leaf early blight", "Potato leaf late blight",
        "Tomato Early blight leaf", "Tomato leaf late blight",
        "Apple Scab Leaf", "Bell_pepper leaf spot", "Corn Gray leaf spot",
        "Tomato Septoria leaf spot", "Tomato leaf bacterial spot",
    ],
    "Rust_Yellowing_Stress": [
        "Apple rust leaf", "Corn rust leaf", "Tomato mold leaf",
    ],
    "Viral_Mosaic_Mildew": [
        "Tomato leaf mosaic virus", "Tomato leaf yellow virus", "Squash Powdery mildew leaf",
    ],
}

FOLDER_TO_CLASS = {
    src.lower().strip(): tgt
    for tgt, sources in CLASS_MAP.items()
    for src in sources
}


def _fetch_tree_from_github():
    headers = {"User-Agent": "AgriPredictorPro/2.0"}
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    for branch in ("master", "main"):
        r = requests.get(
            f"https://api.github.com/repos/{REPO}/git/trees/{branch}?recursive=1",
            headers=headers,
            timeout=20,
        )
        if r.status_code == 200:
            tree = r.json().get("tree", [])
            return branch, [item["path"] for item in tree if item.get("type") == "blob"]
    return None, []


def _download_valid_image(branch: str, repo_path: str, dest_path: str) -> bool:
    url = f"https://raw.githubusercontent.com/{REPO}/{branch}/{quote(repo_path)}"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code != 200 or len(r.content) < 2500:
            return False
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        if min(img.size) < 64:
            return False
        img.thumbnail((640, 640), Image.Resampling.LANCZOS)
        img.save(dest_path, format="JPEG", quality=88)
        return True
    except Exception:
        return False


def main():
    random.seed(42)
    os.makedirs(DATASET_DIR, exist_ok=True)

    # Remove old split folders from v1 so only the 4 crisp classes remain
    for old_cls in ("Leaf_Blight_Scorch", "Fungal_Bacterial_Spot"):
        old_path = os.path.join(DATASET_DIR, old_cls)
        if os.path.isdir(old_path):
            shutil.rmtree(old_path)

    for cls in CLASS_MAP:
        os.makedirs(os.path.join(DATASET_DIR, cls), exist_ok=True)

    print("Syncing 560 real outdoor field leaf images from PlantDoc-Dataset (CC-BY-4.0)...")
    branch, paths = _fetch_tree_from_github()

    by_class = {cls: [] for cls in CLASS_MAP}
    use_local_clone = False
    tmp_clone = "/tmp/plantdoc_tmp"

    if paths:
        for p in paths:
            parts = p.split("/")
            if len(parts) >= 3 and parts[0].lower() in ("train", "test"):
                folder = parts[1].lower().strip()
                if folder in FOLDER_TO_CLASS and p.lower().endswith(IMAGE_EXTS):
                    by_class[FOLDER_TO_CLASS[folder]].append((folder, p))
    else:
        print("GitHub tree API unavailable; using shallow git clone in /tmp...")
        use_local_clone = True
        if os.path.exists(tmp_clone):
            shutil.rmtree(tmp_clone)
        subprocess.run(["git", "clone", "--depth", "1", f"https://github.com/{REPO}.git", tmp_clone], check=True)
        for split in ("train", "test"):
            sp_dir = os.path.join(tmp_clone, split)
            if not os.path.isdir(sp_dir):
                continue
            for folder in os.listdir(sp_dir):
                fl = folder.lower().strip()
                if fl in FOLDER_TO_CLASS:
                    fdir = os.path.join(sp_dir, folder)
                    for fn in os.listdir(fdir):
                        if fn.lower().endswith(IMAGE_EXTS):
                            by_class[FOLDER_TO_CLASS[fl]].append((fl, os.path.join(fdir, fn)))

    total_saved = 0
    for cls, candidates in by_class.items():
        cls_dir = os.path.join(DATASET_DIR, cls)
        # Fresh balanced draw for clean non-duplicate sampling
        for f in os.listdir(cls_dir):
            if f.startswith(cls.lower() + "_"):
                try:
                    os.remove(os.path.join(cls_dir, f))
                except OSError:
                    pass

        user_custom = [f for f in os.listdir(cls_dir) if f.lower().endswith(IMAGE_EXTS)]
        need = max(0, PER_CLASS_TARGET - len(user_custom))

        grouped = {}
        for folder, path in candidates:
            grouped.setdefault(folder, []).append(path)
        for fl in grouped:
            random.shuffle(grouped[fl])

        ordered = []
        sub_keys = sorted(grouped.keys())
        while any(grouped[k] for k in sub_keys):
            for k in sub_keys:
                if grouped[k]:
                    ordered.append(grouped[k].pop())

        saved = len(user_custom)
        if use_local_clone:
            for src_path in ordered:
                if saved >= PER_CLASS_TARGET:
                    break
                try:
                    img = Image.open(src_path).convert("RGB")
                    if min(img.size) < 64:
                        continue
                    img.thumbnail((640, 640), Image.Resampling.LANCZOS)
                    out_p = os.path.join(cls_dir, f"{cls.lower()}_{saved + 1:03d}.jpg")
                    img.save(out_p, format="JPEG", quality=88)
                    saved += 1
                except Exception:
                    continue
        else:
            batch = ordered[: need + 35]
            with ThreadPoolExecutor(max_workers=16) as pool:
                futs = []
                for idx, rp in enumerate(batch):
                    out_p = os.path.join(cls_dir, f"{cls.lower()}_{saved + idx + 1:03d}.jpg")
                    futs.append((out_p, pool.submit(_download_valid_image, branch, rp, out_p)))
                kept = 0
                for out_p, fut in futs:
                    if fut.result():
                        if saved + kept < PER_CLASS_TARGET:
                            kept += 1
                        else:
                            try:
                                os.remove(out_p)
                            except OSError:
                                pass
                saved += kept

        print(f"  ✅ {cls:24}: {saved} real field images saved")
        total_saved += saved

    if use_local_clone and os.path.exists(tmp_clone):
        shutil.rmtree(tmp_clone, ignore_errors=True)

    print(f"\n🌿 Dataset ready: {total_saved} verified real outdoor field images in ./{DATASET_DIR}/")


if __name__ == "__main__":
    main()
