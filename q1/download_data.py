import shutil
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.datasets import fetch_olivetti_faces
import torchvision
from torchvision import transforms

def save_image(img_array: np.ndarray, path: Path):
    """Save a normalized float/uint8 numpy array as an image."""
    if img_array.dtype != np.uint8:
        # Assuming float in [0, 1]
        img_array = (img_array * 255).clip(0, 255).astype(np.uint8)
    
    Image.fromarray(img_array).save(path)

def setup_directories():
    root = Path("data")
    if root.exists():
        print(f"Removing existing data directory: {root}")
        shutil.rmtree(root)
    
    dirs = [
        "data/q1_face/train", "data/q1_face/val", "data/q1_face/test",
        "data/q1_binary/train/face", "data/q1_binary/train/non_face",
        "data/q1_binary/val/face", "data/q1_binary/val/non_face",
        "data/q1_binary/test/face", "data/q1_binary/test/non_face",
        "data/q1_detect_images"
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    return Path("data")

def process_faces(data_root: Path):
    print("Downloading/Loading Olivetti Faces (ORL)...")
    # specific random_state for reproducibility
    faces_data = fetch_olivetti_faces(shuffle=True, random_state=42)
    images = faces_data.images  # (400, 64, 64) float32
    target = faces_data.target  # (400,) int

    # 40 subjects, 10 images each.
    # We will split per subject: 6 train, 2 val, 2 test
    
    # Track counts for binary dataset
    binary_faces = {"train": [], "val": [], "test": []}
    
    unique_subjects = np.unique(target)
    
    for subject_id in unique_subjects:
        # Get all indices for this subject
        indices = np.where(target == subject_id)[0]
        # Shuffle indices for this subject just in case, though fetch_olivetti_faces(shuffle=True) shuffles globally
        # But wait, shuffle=True in fetch_olivetti_faces shuffles the order of images returned but KEEPS the target aligned.
        # However, it mixes up the order so we can't assume 0-9 are subject 0.
        # So finding indices is correct.
        
        # We need to take the first 10 for this subject (there are exactly 10 per subject)
        subject_imgs = images[indices]
        
        # Split: 6 train, 2 val, 2 test
        # Since we shuffled globally, let's just take them in order they appear in the shuffled list
        # Actually, let's keep it simple.
        
        train_imgs = subject_imgs[:6]
        val_imgs = subject_imgs[6:8]
        test_imgs = subject_imgs[8:]
        
        # 1. Save to q1_face (Multiclass)
        # Create subject directories
        (data_root / "q1_face/train" / f"s{subject_id}").mkdir(exist_ok=True)
        (data_root / "q1_face/val" / f"s{subject_id}").mkdir(exist_ok=True)
        (data_root / "q1_face/test" / f"s{subject_id}").mkdir(exist_ok=True)
        
        for idx, img in enumerate(train_imgs):
            path = data_root / "q1_face/train" / f"s{subject_id}" / f"{idx}.jpg"
            save_image(img, path)
            binary_faces["train"].append(img)
            
        for idx, img in enumerate(val_imgs):
            path = data_root / "q1_face/val" / f"s{subject_id}" / f"{idx}.jpg"
            save_image(img, path)
            binary_faces["val"].append(img)
            
        for idx, img in enumerate(test_imgs):
            path = data_root / "q1_face/test" / f"s{subject_id}" / f"{idx}.jpg"
            save_image(img, path)
            binary_faces["test"].append(img)

    # 2. Save to q1_binary (Face vs Non-Face)
    # We just save the collected faces to the 'face' folder
    for split in ["train", "val", "test"]:
        for idx, img in enumerate(binary_faces[split]):
            path = data_root / "q1_binary" / split / "face" / f"{idx}.jpg"
            save_image(img, path)

    print(f"Faces processed. Train: {len(binary_faces['train'])}, Val: {len(binary_faces['val'])}, Test: {len(binary_faces['test'])}")
    return len(binary_faces['train']), len(binary_faces['val']), len(binary_faces['test'])

def process_non_faces(data_root: Path, counts: tuple[int, int, int]):
    print("Downloading/Loading CIFAR-10 for Non-Faces...")
    # We verify SSL certificate might be an issue on some macs, but usually torchvision handles it or user has certs.
    
    dataset = torchvision.datasets.CIFAR10(root='./temp_data', train=True, download=True)
    
    # Non-animal classes in CIFAR-10:
    # 0: airplane, 1: automobile, 8: ship, 9: truck
    non_animal_classes = [0, 1, 8, 9]
    
    non_face_images = []
    for img, label in dataset:
        if label in non_animal_classes:
            # Convert to grayscale and resize to 64x64 to match faces
            img_gray = img.convert("L").resize((64, 64), Image.Resampling.BILINEAR)
            non_face_images.append(np.array(img_gray))
    
    # Shuffle
    np.random.seed(42)
    np.random.shuffle(non_face_images)
    
    train_count, val_count, test_count = counts
    
    # We need to match the face counts exactly for a balanced dataset (as requested in plan)
    # total needed
    total_needed = train_count + val_count + test_count
    if len(non_face_images) < total_needed:
        print(f"Warning: Not enough non-face images found ({len(non_face_images)}), duplicating...")
        non_face_images = non_face_images * (total_needed // len(non_face_images) + 1)
        
    train_imgs = non_face_images[:train_count]
    val_imgs = non_face_images[train_count:train_count+val_count]
    test_imgs = non_face_images[train_count+val_count:train_count+val_count+test_count]
    
    splits = [("train", train_imgs), ("val", val_imgs), ("test", test_imgs)]
    
    for split_name, imgs in splits:
        for idx, img in enumerate(imgs):
            path = data_root / "q1_binary" / split_name / "non_face" / f"{idx}.jpg"
            save_image(img, path)
            
    print(f"Non-faces processed. Train: {len(train_imgs)}, Val: {len(val_imgs)}, Test: {len(test_imgs)}")
    
    # Cleanup temp
    shutil.rmtree("./temp_data", ignore_errors=True)

def create_detection_images(data_root: Path):
    """
    Create a few synthetic 'detection' images by pasting faces onto a compiled background.
    This is for Part IV validation.
    """
    print("Generating synthetic detection images...")
    # Load a few faces
    face_dir = data_root / "q1_binary/test/face"
    faces = list(face_dir.glob("*.jpg"))[:5]
    
    # Create a blank canvas (big image)
    canvas_size = (512, 512)
    
    for i in range(3):
        bg = Image.new('L', canvas_size, color=128) # Grey background
        # Add some random noise
        bg_arr = np.random.randint(0, 255, size=(512, 512), dtype=np.uint8)
        bg = Image.fromarray(bg_arr)
        
        # Paste faces at random locations
        for _ in range(3): # 3 faces per image
            face_path = np.random.choice(faces)
            face = Image.open(face_path)
            # Random scale
            scale = np.random.uniform(0.8, 1.5)
            new_size = (int(64 * scale), int(64 * scale))
            face_resized = face.resize(new_size)
            
            x = np.random.randint(0, 512 - new_size[0])
            y = np.random.randint(0, 512 - new_size[1])
            
            bg.paste(face_resized, (x, y))
            
        bg.save(data_root / "q1_detect_images" / f"test_scene_{i}.jpg")

if __name__ == "__main__":
    data_root = setup_directories()
    t, v, te = process_faces(data_root)
    process_non_faces(data_root, (t, v, te))
    create_detection_images(data_root)
    print("Data setup complete.")
