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

## Train CHB-MIT CNN

python -m training.train --dataset chb --model cnn --epochs 5

## Train CHB-MIT LSTM

python -m training.train --dataset chb --model lstm --epochs 5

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

The current prototype uses a random window-level train/validation/test split. This is suitable for a fast prototype but is not a rigorous patient-independent clinical evaluation.

The displayed results must be the actual results produced by your own training runs. Do not claim fixed accuracy values unless your run reproduces them.