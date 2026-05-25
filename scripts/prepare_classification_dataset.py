# SCRIPT 10
from pathlib import Path
import shutil

SOURCE_DIR = Path("./cropped_nodules/unlabeled")

OUTPUT_DIR = Path("./classification_dataset")

BENIGN_DIR = OUTPUT_DIR / "benign"
MALIGNANT_DIR = OUTPUT_DIR / "malignant"
UNCERTAIN_DIR = OUTPUT_DIR / "uncertain"

BENIGN_DIR.mkdir(parents=True, exist_ok=True)
MALIGNANT_DIR.mkdir(parents=True, exist_ok=True)
UNCERTAIN_DIR.mkdir(parents=True, exist_ok=True)

print("\nDataset folders created:")
print(BENIGN_DIR)
print(MALIGNANT_DIR)
print(UNCERTAIN_DIR)

print("\nNext step:")
print("Assign crops to folders based on labels.")