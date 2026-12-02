# Epilepsy Project V2

## Folder structure

Epilepsy_Project_V2/
├── data/
│   ├── raw/
│   │   ├── bonn/
│   │   └── chb01/
│   └── processed/
├── models/
├── reports/
├── src/
│   ├── data_utils.py
│   └── models.py
├── training/
│   └── train.py
├── app.py
├── requirements.txt
└── README.md

## Install

pip install -r requirements.txt

## Train CHB-MIT CNN (all patients, patient-wise split)

python -m training.train --dataset chb --model cnn --patients all --epochs 8 --per_class 40 --seizure_files_only

## Train CHB-MIT LSTM (all patients, patient-wise split)

python -m training.train --dataset chb --model lstm --patients all --epochs 8 --per_class 40 --seizure_files_only

New all-patient checkpoints are written to `models/cnn_chb_all.pt` and `models/lstm_chb_all.pt`. Existing `models/cnn_chb.pt` and `models/lstm_chb.pt` are not overwritten.

## Evaluate CHB-MIT models on chb01–chb24

python -m training.evaluate_chb_all

## Train Bonn CNN

python -m training.train --dataset bonn --model cnn --epochs 5

## Train Bonn LSTM

python -m training.train --dataset bonn --model lstm --epochs 5

## Run Streamlit

streamlit run app.py

## Important

CHB-MIT uses Interictal, Preictal and Ictal labels. The prototype defines a 30-minute preictal period before seizure onset.

Bonn uses Healthy, Interictal and Ictal labels. Bonn does not provide a preictal class.

Single-channel and multi-channel EEG are handled through separate pipelines and models.

CHB-MIT training uses a patient-wise train/validation/test split so that no patient appears in more than one split. Bonn training is unchanged.

The displayed results must be the actual results produced by your own training runs. Do not claim fixed accuracy values unless your run reproduces them.