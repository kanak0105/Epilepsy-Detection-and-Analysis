"""
Check all 24 patients: count EDFs, matched channels, seizure files, and class distribution
without loading full data into memory.
"""
import mne, os, glob, warnings, re
warnings.filterwarnings("ignore")

root = r"D:\Final_Year_Project\Egg_dataset\chbmit"

CANONICAL = [
    "FP1-F7","F7-T7","T7-P7","P7-O1",
    "FP1-F3","F3-C3","C3-P3","P3-O1",
    "FP2-F4","F4-C4","C4-P4","P4-O2",
    "FP2-F8","F8-T8","T8-P8","P8-O2",
    "FZ-CZ","CZ-PZ",
    "P7-T7","T7-FT9","FT9-FT10","FT10-T8","T8-P8",
]

def normalize(name):
    if not name:
        return None
    n = str(name).strip().upper().replace(" ","")
    n = re.sub(r"^EEG","",n)
    n = n.replace("_","-")
    n = re.sub(r"-\d+$","",n)
    if n in {"","-",".","--",".-"} or n.startswith(("--",".-")):
        return None
    return n

canonical_set = {normalize(c) for c in CANONICAL}

print(f"{'Patient':<8} {'EDFs':>5} {'SzFiles':>8} {'Ch':>4} {'Matched':>8} {'SF':>6}")
print("-"*50)

for i in range(1,25):
    pid = f"chb{i:02d}"
    pdir = os.path.join(root, pid)
    if not os.path.isdir(pdir):
        print(f"{pid:<8} MISSING")
        continue

    edfs = sorted(glob.glob(os.path.join(pdir,"*.edf")))
    edfs = [e for e in edfs if not e.endswith(".edf.seizures")]

    # parse summary
    summaries = glob.glob(os.path.join(pdir,"*-summary.txt"))
    sz_files = 0
    if summaries:
        info = {}
        start_re = re.compile(r"Seizure(?:\s+\d+)?\s+Start Time:\s*([0-9.]+)",re.I)
        cur = None
        with open(summaries[0], errors="ignore") as f:
            for line in f:
                m = re.match(r"File Name:\s*(.+\.edf)",line.strip(),re.I)
                if m:
                    cur = m.group(1).strip()
                    info.setdefault(cur,[])
                m2 = start_re.match(line.strip())
                if m2 and cur:
                    info[cur].append(float(m2.group(1)))
        sz_files = sum(1 for v in info.values() if v)

    # check channels from first EDF
    sf = "?"
    matched = "?"
    nch = "?"
    if edfs:
        try:
            raw = mne.io.read_raw_edf(edfs[0], preload=False, verbose=False)
            sf = int(raw.info["sfreq"])
            nch = len(raw.ch_names)
            matched = sum(1 for c in raw.ch_names if normalize(c) in canonical_set)
        except Exception as e:
            sf = f"ERR"

    print(f"{pid:<8} {len(edfs):>5} {sz_files:>8} {nch:>4} {matched:>8} {sf:>6}")

print()
print("Done.")
