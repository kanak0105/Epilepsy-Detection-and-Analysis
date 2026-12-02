import os, torch, sys
sys.path.insert(0, '.')

# Simulate model path selection for CHB with CNN (same logic as app.py)
arch = 'cnn'
model_key = 'chb'
candidate_paths = [
    f'models/{arch}_{model_key}_all.pt',
    f'models/{arch}_{model_key}_v2.pt',
    f'models/{arch}_{model_key}.pt',
]
model_path = next((p for p in candidate_paths if os.path.exists(p)), candidate_paths[-1])
print(f'CNN CHB model: {model_path}  exists={os.path.exists(model_path)}')

ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
print(f'  classes        : {ckpt.get("classes")}')
print(f'  input_channels : {ckpt.get("input_channels")}')
print(f'  test_accuracy  : {ckpt.get("test_accuracy")}')
print(f'  test_bal_acc   : {ckpt.get("test_balanced_accuracy")}')
print(f'  model_type     : {ckpt.get("model_type")}')
print(f'  patients count : {len(ckpt.get("patients", []))}')
print(f'  patient_split  : {ckpt.get("patient_split")}')

# Test inference
from src.models import EEGCNN
import numpy as np
state = ckpt['model_state']
in_ch = int(state['features.0.weight'].shape[1])
n_cl = int(state['classifier.weight'].shape[0])
model = EEGCNN(in_ch, n_cl)
model.load_state_dict(state)
model.eval()
x = torch.randn(1, in_ch, 512)
with torch.no_grad():
    out = model(x)
print(f'  Inference OK: input=({in_ch},512) -> output={tuple(out.shape)}')
