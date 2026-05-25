import os
import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from tqdm import tqdm

# -----------------------------
# PATHS
# -----------------------------
LUNA_ROOT = r"G:\Luna preprocessing shit\LUNA16 DATASET"
OUTPUT_DIR = "processed_dataset"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# -----------------------------
# LOAD CT
# -----------------------------
def load_ct(path):
    itk_img = sitk.ReadImage(path)
    image = sitk.GetArrayFromImage(itk_img)  # [D,H,W]
    spacing = np.array(itk_img.GetSpacing())[::-1]
    return image, spacing


# -----------------------------
# RESAMPLE
# -----------------------------
def resample(image, spacing, new_spacing=[1,1,1]):
    resize_factor = spacing / new_spacing
    new_shape = np.round(image.shape * resize_factor)
    real_resize_factor = new_shape / image.shape
    
    image = ndimage.zoom(image, real_resize_factor, order=1)
    return image


# -----------------------------
# NORMALIZE
# -----------------------------
def normalize(image):
    image = np.clip(image, -1000, 400)
    image = (image + 1000) / 1400
    return image.astype(np.float32)


# -----------------------------
# LUNG MASK (basic but usable)
# -----------------------------
def generate_lung_mask(image):
    # Step 1: Threshold
    binary = image < -400

    # Step 2: Clean noise
    binary = ndimage.binary_opening(binary, structure=np.ones((3,3,3)))

    # Step 3: Label connected components
    labeled, num = ndimage.label(binary)

    if num == 0:
        return np.zeros_like(image, dtype=np.uint8)

    # Step 4: Get component sizes safely
    component_sizes = np.bincount(labeled.ravel())

    # Ignore background (label 0)
    component_sizes[0] = 0

    # Step 5: Keep largest components (lungs)
    largest_labels = component_sizes.argsort()[-2:]  # top 2

    mask = np.isin(labeled, largest_labels)

    return mask.astype(np.uint8)


# -----------------------------
# GET PATHS
# -----------------------------
def get_all_ct_paths(root):
    paths = []
    
    for dirpath, _, filenames in os.walk(root):
        for f in filenames:
            if f.endswith(".mhd"):
                paths.append(os.path.join(dirpath, f))
    
    return sorted(paths)


# -----------------------------
# PROCESS + SAVE
# -----------------------------
def preprocess_all():
    paths = get_all_ct_paths(LUNA_ROOT)
    
    for p in tqdm(paths):
        case_id = os.path.basename(p).replace(".mhd", "")
        
        img, spacing = load_ct(p)
        img = resample(img, spacing)
        
        mask = generate_lung_mask(img)
        img = normalize(img)
        
        np.save(os.path.join(OUTPUT_DIR, f"{case_id}_img.npy"), img)
        np.save(os.path.join(OUTPUT_DIR, f"{case_id}_mask.npy"), mask)


if __name__ == "__main__":
    preprocess_all()