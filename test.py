import SimpleITK as sitk
import numpy as np
from scipy import ndimage


# -----------------------------
# LOAD CT (.mhd)
# -----------------------------
def load_ct(path):
    itk_img = sitk.ReadImage(path)
    
    image = sitk.GetArrayFromImage(itk_img)  # [D, H, W]
    spacing = np.array(itk_img.GetSpacing())[::-1]  # (z, y, x)
    origin = itk_img.GetOrigin()
    
    return image, spacing, origin


# -----------------------------
# RESAMPLE TO 1mm³
# -----------------------------
def resample(image, spacing, new_spacing=[1, 1, 1]):
    resize_factor = spacing / new_spacing
    new_shape = np.round(image.shape * resize_factor).astype(int)
    
    real_resize_factor = new_shape / image.shape
    new_spacing = spacing / real_resize_factor

    image_resampled = ndimage.zoom(image, real_resize_factor, order=1)
    
    return image_resampled, new_spacing


# -----------------------------
# HU CLIPPING + NORMALIZATION
# -----------------------------
def normalize(image):
    # Clip to lung window
    image = np.clip(image, -1000, 400)
    
    # Normalize to [0, 1]
    image = (image + 1000) / 1400
    
    return image.astype(np.float32)


# -----------------------------
# BASIC LUNG MASK (fallback)
# -----------------------------
def generate_lung_mask(image):
    """
    image: HU values (before normalization)
    """
    binary = image < -400  # lungs are low density
    
    # Remove small noise
    binary = ndimage.binary_opening(binary, structure=np.ones((3,3,3)))
    
    # Keep largest connected components (lungs)
    labeled, num = ndimage.label(binary)
    sizes = ndimage.sum(binary, labeled, range(num + 1))
    
    mask = sizes > np.percentile(sizes, 90)
    cleaned = mask[labeled]
    
    return cleaned.astype(np.uint8)


# -----------------------------
# FULL PIPELINE
# -----------------------------
def preprocess_ct(path, generate_mask_flag=True):
    
    # Load
    image, spacing, origin = load_ct(path)
    
    # Resample
    image, new_spacing = resample(image, spacing, [1,1,1])
    
    # Generate mask BEFORE normalization
    if generate_mask_flag:
        lung_mask = generate_lung_mask(image)
    else:
        lung_mask = None
    
    # Normalize
    image = normalize(image)
    
    return image, lung_mask, new_spacing