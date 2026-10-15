import torch

paths = [
    'models/cnn_bonn.pt',
    'models/cnn_chb.pt',
    'models/lstm_bonn.pt',
    'models/lstm_chb.pt',
]

lines = []
for path in paths:
    try:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        if isinstance(ck, dict):
            lines.append(f"{path}: channels={ck.get('input_channels')}, classes={ck.get('classes')}")
        else:
            lines.append(f"{path}: raw state_dict, keys={list(ck.keys())[:5]}")
    except Exception as e:
        lines.append(f"{path}: ERROR - {e}")

with open('check_output.txt', 'w') as f:
    f.write('\n'.join(lines))

print('Done. Check check_output.txt')
