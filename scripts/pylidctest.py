import os
import pylidc as pl
from pylidc import Scan

print("CONFIG FILE EXISTS:")
print(os.path.exists(r"C:\Users\Ant PC\pylidc.conf"))

print("\nSCAN COUNT:")
print(pl.query(pl.Scan).count())

scan = pl.query(pl.Scan).first()

print("\nFIRST PATIENT:")
print(scan.patient_id)

print("\nATTEMPTING DICOM PATH:")
print(scan.get_path_to_dicom_files())