"""
Quick validation: try loading 2 EDFs from each patient to catch any errors.
Tests the full pipeline: EDF read -> channel align -> window creation -> label assignment.
"""
import sys, os, warnings
sys.path.insert(0, r"d:\Final_Year_Project\Epilepsy_Project_V6")
warnings.filterwarnings("ignore")

from src.data_utils import (
    make_chb_dataset, list_chb_patients, discover_chb_edf_files,
    find_chb_summary, parse_chb_summary
)

CHB_ROOT = r"D:\Final_Year_Project\Egg_dataset\chbmit"

patients, parent = list_chb_patients(CHB_ROOT)
print(f"Found {len(patients)} patients\n")

passed, failed = [], []
for pid in patients:
    patient_root = os.path.join(parent, pid)
    try:
        all_files = discover_chb_edf_files(patient_root)
        # Only use first 2 files per patient for speed
        files = all_files[:2]
        X, y = make_chb_dataset(
            patient_root,
            files,
            per_class=10,
            target_fs=256,
            target_channels=23,
            patient_id=pid,
            shuffle=False,
            quiet=True
        )
        import numpy as np
        counts = dict(zip(*np.unique(y, return_counts=True)))
        print(f"PASS {pid}: X={X.shape} labels={counts}")
        passed.append(pid)
    except Exception as e:
        print(f"FAIL {pid}: {e}")
        failed.append((pid, str(e)))

print(f"\n=== Summary ===")
print(f"Passed: {len(passed)}/24")
if failed:
    print(f"Failed: {len(failed)}")
    for pid, err in failed:
        print(f"  {pid}: {err}")
