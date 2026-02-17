import os
import sys
import subprocess
import cv2
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import random

# =========================================================
# 1. PATH CONFIG
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HRVITON_DIR = os.path.join(BASE_DIR, "HR-VITON")

DATA_ROOT = os.path.join(HRVITON_DIR, "data", "test")
IMAGE_DIR = os.path.join(DATA_ROOT, "image")
CLOTH_DIR = os.path.join(DATA_ROOT, "cloth")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("[INFO] HR-VITON base:", HRVITON_DIR)
print("[INFO] IMAGE_DIR     :", IMAGE_DIR)
print("[INFO] CLOTH_DIR     :", CLOTH_DIR)


# =========================================================
# 2. UTIL: LIST IMAGES & PICK RANDOM MIX-AND-MATCH PAIR
# =========================================================
def list_images(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )


def pick_single_pair():
    person_files = list_images(IMAGE_DIR)
    cloth_files = list_images(CLOTH_DIR)

    if not person_files:
        print("[FATAL] No image files found in:", IMAGE_DIR)
        sys.exit(1)

    if not cloth_files:
        print("[FATAL] No cloth files found in:", CLOTH_DIR)
        sys.exit(1)

    # --- UPDATED SECTION: FORCE MIX AND MATCH ---

    # 1. Pick a random person
    person_file = random.choice(person_files)

    # 2. Pick a random cloth
    cloth_file = random.choice(cloth_files)

    # 3. Ensure we didn't accidentally pick the exact same file (unless only 1 file exists)
    #    We want Person A + Cloth B, not Person A + Cloth A
    max_attempts = 10
    attempts = 0
    while cloth_file == person_file and len(cloth_files) > 1 and attempts < max_attempts:
        cloth_file = random.choice(cloth_files)
        attempts += 1

    person_path = os.path.join(IMAGE_DIR, person_file)
    cloth_path = os.path.join(CLOTH_DIR, cloth_file)

    print("\n[INFO] Selected Mix-and-Match Pair:")
    print(f"  Person: {person_file}")
    print(f"  Cloth : {cloth_file}")

    if not os.path.exists(person_path):
        print("[FATAL] Selected person image does NOT exist on disk!")
        sys.exit(1)

    if not os.path.exists(cloth_path):
        print("[FATAL] Selected cloth image does NOT exist on disk!")
        sys.exit(1)

    return person_file, cloth_file, person_path, cloth_path


# =========================================================
# 3. WRITE pairs1.txt FOR HR-VITON
# =========================================================
def write_pairs_file(person_file, cloth_file):
    pair_list_path = os.path.join(HRVITON_DIR, "data", "pairs1.txt")
    with open(pair_list_path, "w", encoding="utf-8") as f:
        f.write(f"{person_file} {cloth_file}\n")

    print(f"[INFO] Wrote pair to: {pair_list_path}\n")
    return pair_list_path


# =========================================================
# 4. TRY TO RUN HR-VITON (test_generator.py)
# =========================================================
def run_hrviton():
    """
    Run HR-VITON test_generator.py on CPU.
    Returns True if it seems successful, else False.
    """
    python_exe = os.path.join(BASE_DIR, "venv", "Scripts", "python.exe")
    dataroot = os.path.join(HRVITON_DIR, "data")

    # Arguments for the test script
    cmd = [
        python_exe,
        "test_generator.py",
        "--occlusion",
        "--cuda", "False",
        "--gpu_ids", "-1",
        "--dataroot", dataroot,
        "--data_list", "pairs1.txt",
        "--output_dir", OUTPUT_FOLDER,
    ]

    print("[INFO] Running HR-VITON with command:")
    print(" ".join(cmd))

    try:
        subprocess.run(cmd, cwd=HRVITON_DIR, check=True)
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] HR-VITON (test_generator.py) failed with exit code {e.returncode}")
        return False

    print("[INFO] HR-VITON completed without subprocess error.")
    return True


def find_latest_png(folder):
    """
    Find the newest PNG file in a folder (HR-VITON output).
    """
    pngs = []
    if not os.path.exists(folder):
        return None

    for f in os.listdir(folder):
        if f.lower().endswith(".png"):
            full = os.path.join(folder, f)
            pngs.append(full)

    if not pngs:
        return None

    pngs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return pngs[0]


# =========================================================
# 5. SIMPLE TRY-ON FALLBACK (NO HR-VITON DATA NEEDED)
# =========================================================
def simple_tryon(person_path, cloth_path, output_path):
    """
    Fallback method if HR-VITON fails.
    """
    print("[INFO] Running SIMPLE try-on fallback...")

    person_bgr = cv2.imread(person_path)
    cloth_bgr = cv2.imread(cloth_path)

    if person_bgr is None:
        raise RuntimeError(f"Could not read person image: {person_path}")
    if cloth_bgr is None:
        raise RuntimeError(f"Could not read cloth image: {cloth_path}")

    person_rgb = cv2.cvtColor(person_bgr, cv2.COLOR_BGR2RGB)
    cloth_rgb = cv2.cvtColor(cloth_bgr, cv2.COLOR_BGR2RGB)

    h_p, w_p = person_rgb.shape[:2]

    # Masking Person
    mask = np.zeros((h_p, w_p), np.uint8)
    rect = (int(w_p * 0.05), int(h_p * 0.05), int(w_p * 0.9), int(h_p * 0.9))
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    cv2.grabCut(person_rgb, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
    person_mask = np.where((mask == 2) | (mask == 0), 0, 1).astype("uint8")
    person_cut = person_rgb * person_mask[:, :, np.newaxis]

    # Resize Cloth
    h_c, w_c = cloth_rgb.shape[:2]
    aspect_ratio = w_c / float(h_c)
    new_cloth_h = int(h_p * 0.45)
    new_cloth_w = int(new_cloth_h * aspect_ratio)
    new_cloth_w = min(new_cloth_w, w_p - 10)

    cloth_resized = cv2.resize(cloth_rgb, (new_cloth_w, new_cloth_h), interpolation=cv2.INTER_AREA)

    # Cloth Alpha
    cloth_gray = cv2.cvtColor(cloth_resized, cv2.COLOR_RGB2GRAY)
    _, cloth_alpha = cv2.threshold(cloth_gray, 240, 255, cv2.THRESH_BINARY_INV)
    cloth_alpha = cloth_alpha.astype(np.float32) / 255.0
    cloth_alpha_3 = np.dstack([cloth_alpha] * 3)

    # Overlay
    x_offset = (w_p - new_cloth_w) // 2
    y_offset = int(h_p * 0.2)
    result = person_cut.copy()

    roi = result[y_offset:y_offset + new_cloth_h, x_offset:x_offset + new_cloth_w, :]
    if roi.shape[0] == new_cloth_h and roi.shape[1] == new_cloth_w:
        blended = (roi * (1.0 - cloth_alpha_3) + cloth_resized * cloth_alpha_3).astype(np.uint8)
        result[y_offset:y_offset + new_cloth_h, x_offset:x_offset + new_cloth_w, :] = blended

    # Save
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 3, 1);
    plt.imshow(person_rgb);
    plt.title("Person");
    plt.axis("off")
    plt.subplot(1, 3, 2);
    plt.imshow(cloth_rgb);
    plt.title("Cloth");
    plt.axis("off")
    plt.subplot(1, 3, 3);
    plt.imshow(result);
    plt.title("Fallback Result");
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print("[INFO] Simple try-on result saved at:", output_path)
    return output_path


# =========================================================
# 6. MAIN
# =========================================================
def main():
    # 1) Pick pair and write pairs1.txt
    person_file, cloth_file, person_path, cloth_path = pick_single_pair()
    write_pairs_file(person_file, cloth_file)

    # 2) Try HR-VITON
    print("[INFO] Attempting HR-VITON deep try-on...")
    success_hr = run_hrviton()

    if success_hr:
        latest_png = find_latest_png(OUTPUT_FOLDER)
        if latest_png:
            print("\n[INFO] HR-VITON output PNG found:")
            print("      ", latest_png)
            print("[INFO] Use this image as your final deep-learning try-on result.")
            return
        else:
            print("[WARN] HR-VITON ran, but no PNG found in output folder.")

    # 3) Fallback
    print("\n[INFO] Falling back to SIMPLE try-on (no HR-VITON annotations).")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    simple_out = os.path.join(OUTPUT_FOLDER, f"simple_tryon_{timestamp}.png")
    simple_tryon(person_path, cloth_path, simple_out)


if __name__ == "__main__":
    main()