import pylidc as pl
from pylidc.Scan import _get_dicom_file_path_from_config


scans = pl.query(pl.Scan)

print(f"Total scans found: {scans.count()}")

scan = scans.first()

print("\nFirst scan:")
print(scan.patient_id)
print("Checking for pylidc.config...")
print(_get_dicom_file_path_from_config())