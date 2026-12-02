import torch, json, sys
sys.path.insert(0, r"d:\Final_Year_Project\Epilepsy_Project_V6")

for f in ["models/cnn_chb.pt", "models/lstm_chb.pt"]:
    try:
        ckpt = torch.load(f, map_location="cpu", weights_only=False)
        keys_to_show = ["model_type","classes","input_channels","test_accuracy",
                        "test_balanced_accuracy","epochs_trained","patients","chb_root","patient_split"]
        print(f"\n=== {f} ===")
        for k in keys_to_show:
            if k in ckpt:
                print(f"  {k}: {ckpt[k]}")
        print(f"  state_dict keys[:3]: {list(ckpt.get('model_state',ckpt).keys())[:3]}")
    except Exception as e:
        print(f"Error loading {f}: {e}")
