from pathlib import Path
import shutil
import pydicom

BASE_DIR = Path(
    "G:/LungCancerDetection/LIDC-IDRIdataset/lidc_idri"
)

print("Rebuilding LIDC directory structure...")

for patient_dir in BASE_DIR.iterdir():

    if not patient_dir.is_dir():
        continue

    print(f"\nProcessing {patient_dir.name}")

    # collect ALL dcm files recursively
    dcm_files = list(patient_dir.rglob("*.dcm"))

    if len(dcm_files) == 0:
        continue

    for dcm_path in dcm_files:

        try:

            ds = pydicom.dcmread(
                str(dcm_path),
                stop_before_pixels=True
            )

            study_uid = ds.StudyInstanceUID
            series_uid = ds.SeriesInstanceUID

            target_dir = (
                patient_dir /
                study_uid /
                series_uid
            )

            target_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            target_path = target_dir / dcm_path.name

            # skip if already moved
            if target_path.exists():
                continue

            shutil.move(
                str(dcm_path),
                str(target_path)
            )

        except Exception as e:

            print(f"Error with {dcm_path}: {e}")

print("\nDONE.")