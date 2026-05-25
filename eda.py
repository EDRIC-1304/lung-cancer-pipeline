import os
import numpy as np
import SimpleITK as sitk
from tqdm import tqdm

# =============================
# CONFIG
# =============================
CT_DIR = r"LUNA16 DATASET/subset0/subset0"
MASK_DIR = r"LUNA16 DATASET/seg-lungs-LUNA16/seg-lungs-LUNA16"

LOG_FILE = "eda_report.txt"

# =============================
# LOAD
# =============================
def load_mhd(path):
    img = sitk.ReadImage(path)
    vol = sitk.GetArrayFromImage(img)
    spacing = img.GetSpacing()
    return vol, spacing

# =============================
# LOGGER
# =============================
def log(msg):
    print(msg)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

# =============================
# CHECK FUNCTIONS
# =============================
def check_hu_range(vol):
    mn, mx = vol.min(), vol.max()

    if mn < -4000 or mx > 4000:
        return False, f"HU out of bounds ({mn}, {mx})"

    return True, f"HU OK ({mn}, {mx})"


def check_mask_coverage(mask):
    coverage = np.mean(mask)

    if coverage < 0.01:
        return False, f"Too small mask ({coverage:.4f})"

    if coverage > 0.9:
        return False, f"Too large mask ({coverage:.4f})"

    return True, f"Mask OK ({coverage:.4f})"


def check_useful_slices(vol):
    useful = sum(np.mean(s) > -900 for s in vol)
    ratio = useful / len(vol)

    if ratio < 0.1:
        return False, f"Too few useful slices ({ratio:.2f})"

    return True, f"Useful OK ({ratio:.2f})"


def check_shape(ct, mask):
    if ct.shape != mask.shape:
        return False, f"Shape mismatch {ct.shape} vs {mask.shape}"

    return True, "Shape OK"


# =============================
# MAIN EDA
# =============================
def run_eda():
    # reset log
    open(LOG_FILE, "w").close()

    ct_files = [f for f in os.listdir(CT_DIR) if f.endswith(".mhd")]

    log(f"Total scans: {len(ct_files)}\n")

    stats_slices = []

    for file in tqdm(ct_files):
        scan_id = file.replace(".mhd", "")
        ct_path = os.path.join(CT_DIR, file)
        mask_path = os.path.join(MASK_DIR, file)

        log(f"\n===== {scan_id} =====")

        if not os.path.exists(mask_path):
            log("[FAIL] Missing mask")
            continue

        try:
            ct, spacing = load_mhd(ct_path)
            mask, _ = load_mhd(mask_path)
        except Exception as e:
            log(f"[FAIL] Load error: {e}")
            continue

        # ---- checks ----
        checks = []

        ok, msg = check_shape(ct, mask)
        checks.append((ok, msg))

        ok, msg = check_hu_range(ct)
        checks.append((ok, msg))

        ok, msg = check_mask_coverage(mask)
        checks.append((ok, msg))

        ok, msg = check_useful_slices(ct)
        checks.append((ok, msg))

        # ---- log results ----
        failed = False
        for ok, msg in checks:
            if not ok:
                log(f"[FAIL] {msg}")
                failed = True
            else:
                log(f"[OK] {msg}")

        # ---- stats ----
        stats_slices.append(ct.shape[0])

        if failed:
            log("❌ SCAN FLAGGED")
        else:
            log("✅ SCAN CLEAN")

    # =============================
    # GLOBAL STATS
    # =============================
    log("\n\n===== GLOBAL STATS =====")

    stats_slices = np.array(stats_slices)

    log(f"Min slices: {stats_slices.min()}")
    log(f"Max slices: {stats_slices.max()}")
    log(f"Mean slices: {stats_slices.mean():.2f}")
    log(f"Std slices: {stats_slices.std():.2f}")

    log("\nDone.")

# =============================
# RUN
# =============================
if __name__ == "__main__":
    run_eda()