"""Download and organise data for Q2 (HOG-based Human/Person Detection).

Uses:
- sklearn's Labeled Faces in the Wild (LFW) as the "person/human" source.
- CIFAR-10 non-animal classes as the "non-human" source.

Directory structure created:
  data/q2_person/{train,val,test}/person_<id>/*.jpg   (multiclass, one class per person)
  data/q2_binary/{train,val,test}/{human,non_human}/*.jpg
  data/q2_detect_images/*.jpg

Run:
    python3 -m q2.download_data
"""

import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.datasets import fetch_lfw_people
import torchvision


def save_image(img_array: np.ndarray, path: Path) -> None:
    if img_array.dtype != np.uint8:
        img_array = (img_array * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(img_array).save(path)


def setup_directories() -> Path:
    root = Path("data")
    dirs = [
        "data/q2_person/train", "data/q2_person/val", "data/q2_person/test",
        "data/q2_binary/train/human", "data/q2_binary/train/non_human",
        "data/q2_binary/val/human", "data/q2_binary/val/non_human",
        "data/q2_binary/test/human", "data/q2_binary/test/non_human",
        "data/q2_detect_images",
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    return root


def process_persons(data_root: Path):
    """Fetch LFW people with at least 20 images per person for multiclass."""
    print("Downloading/Loading LFW People (min 20 images per person)...")
    lfw = fetch_lfw_people(min_faces_per_person=20, resize=1.0)
    images = lfw.images  # (N, 125, 94)  uint8-range float
    target = lfw.target
    target_names = lfw.target_names

    binary_humans = {"train": [], "val": [], "test": []}
    unique_ids = np.unique(target)

    for pid in unique_ids:
        indices = np.where(target == pid)[0]
        np.random.seed(42 + int(pid))
        np.random.shuffle(indices)

        n = len(indices)
        n_train = max(1, int(0.6 * n))
        n_val = max(1, int(0.2 * n))
        # rest for test

        train_idx = indices[:n_train]
        val_idx = indices[n_train:n_train + n_val]
        test_idx = indices[n_train + n_val:]

        person_name = target_names[pid].replace(" ", "_")

        for split, idxs in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
            class_dir = data_root / "q2_person" / split / person_name
            class_dir.mkdir(parents=True, exist_ok=True)
            for i, idx in enumerate(idxs):
                img = images[idx]
                path = class_dir / f"{i}.jpg"
                save_image(img, path)
                binary_humans[split].append(img)

    # Save to binary human folder
    for split in ["train", "val", "test"]:
        for idx, img in enumerate(binary_humans[split]):
            path = data_root / "q2_binary" / split / "human" / f"{idx}.jpg"
            save_image(img, path)

    counts = {s: len(binary_humans[s]) for s in ["train", "val", "test"]}
    print(f"Persons processed. {counts}")
    return counts["train"], counts["val"], counts["test"]


def process_non_humans(data_root: Path, counts: tuple[int, int, int]):
    """Use CIFAR-10 non-animal classes as non-human images."""
    print("Loading CIFAR-10 for non-human images...")
    dataset = torchvision.datasets.CIFAR10(root="./temp_data", train=True, download=True)

    non_animal_classes = [0, 1, 8, 9]  # airplane, automobile, ship, truck
    non_human_images = []
    for img, label in dataset:
        if label in non_animal_classes:
            img_gray = img.convert("L").resize((94, 125), Image.Resampling.BILINEAR)
            non_human_images.append(np.array(img_gray))

    np.random.seed(42)
    np.random.shuffle(non_human_images)

    train_count, val_count, test_count = counts
    total_needed = train_count + val_count + test_count

    if len(non_human_images) < total_needed:
        non_human_images = non_human_images * (total_needed // len(non_human_images) + 1)

    train_imgs = non_human_images[:train_count]
    val_imgs = non_human_images[train_count:train_count + val_count]
    test_imgs = non_human_images[train_count + val_count:train_count + val_count + test_count]

    for split_name, imgs in [("train", train_imgs), ("val", val_imgs), ("test", test_imgs)]:
        for idx, img in enumerate(imgs):
            path = data_root / "q2_binary" / split_name / "non_human" / f"{idx}.jpg"
            save_image(img, path)

    print(f"Non-humans processed. Train: {len(train_imgs)}, Val: {len(val_imgs)}, Test: {len(test_imgs)}")
    shutil.rmtree("./temp_data", ignore_errors=True)


def create_detection_images(data_root: Path):
    """Paste person crops onto noisy backgrounds for detection testing."""
    print("Generating synthetic detection images...")
    human_dir = data_root / "q2_binary/test/human"
    humans = list(human_dir.glob("*.jpg"))[:10]
    if not humans:
        print("Warning: No human test images found for detection scenes.")
        return

    for i in range(3):
        np.random.seed(100 + i)
        bg = np.random.randint(80, 200, size=(400, 600), dtype=np.uint8)
        bg_img = Image.fromarray(bg)

        for _ in range(4):
            face_path = np.random.choice(humans)
            face = Image.open(face_path)
            scale = np.random.uniform(0.6, 1.2)
            new_w, new_h = int(94 * scale), int(125 * scale)
            face_resized = face.resize((new_w, new_h))

            x = np.random.randint(0, 600 - new_w)
            y = np.random.randint(0, 400 - new_h)
            bg_img.paste(face_resized, (x, y))

        bg_img.save(data_root / "q2_detect_images" / f"scene_{i}.jpg")
    print("Detection images created.")


if __name__ == "__main__":
    data_root = setup_directories()
    t, v, te = process_persons(data_root)
    process_non_humans(data_root, (t, v, te))
    create_detection_images(data_root)
    print("Q2 data setup complete.")
