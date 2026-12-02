import mne, os, glob, warnings
warnings.filterwarnings("ignore")

root = r"D:\Final_Year_Project\Egg_dataset\chbmit"
patients_to_check = ["chb01","chb06","chb12","chb17","chb24"]
for pid in patients_to_check:
    edfs = sorted(glob.glob(os.path.join(root, pid, "*.edf")))[:1]
    for e in edfs:
        try:
            raw = mne.io.read_raw_edf(e, preload=False, verbose=False)
            sf = raw.info["sfreq"]
            nchan = len(raw.ch_names)
            dur = raw.times[-1]
            print(f"{pid}: sf={sf} n_ch={nchan} dur={dur:.0f}s")
            print(f"  channels: {list(raw.ch_names[:6])}")
        except Exception as ex:
            print(f"{pid}: ERROR {ex}")
