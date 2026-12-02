"""One-time patch: fix CHB-MIT channel message in app.py."""
import re

app_path = r"D:\Final_Year_Project\Epilepsy_Project_V6\app.py"

with open(app_path, "r", encoding="utf-8") as f:
    content = f.read()

# ── 1. Fix channel detection success message ─────────────────────────────────
old_msg = (
    'f"{n_chans}-channel EEG aligned to the CHB-MIT bipolar montage "\n'
    '                    "(compatible with chb01'
)
if old_msg in content:
    # Replace only the two-line string inside the st.success call
    content = content.replace(
        old_msg,
        'f"{n_chans}-channel EEG aligned to the CHB-MIT 23-ch bipolar montage "\n'
        '                    "(all patients chb01',
    )
    print("Message fix applied (line 1).")
else:
    idx = content.find("EEG aligned to the CHB-MIT")
    print(f"Old message not found; nearest match at {idx}: "
          + repr(content[idx:idx+120]) if idx != -1 else "Key text missing entirely")

with open(app_path, "w", encoding="utf-8") as f:
    f.write(content)

print("Done – app.py written.")
