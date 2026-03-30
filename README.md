# 🧠 Early Seizure Onset Detection

An AI model that detects epileptic seizure onset from raw EEG brainwave data, 
built from scratch using PyTorch and the CHB-MIT Scalp EEG Database.

## The Problem
Epilepsy affects 50 million people worldwide. Seizures can often be detected 
seconds-to-minutes before onset from brainwave patterns — but reading EEG data 
requires expensive specialists. This model automates that detection.

## Dataset
CHB-MIT Scalp EEG Database — Children's Hospital Boston & MIT  
Real EEG recordings from pediatric epilepsy patients (PhysioNet)

## Model Architecture
1D Convolutional Neural Network (CNN) with 167,425 parameters
- 3 convolutional blocks with BatchNorm and ReLU
- Adaptive average pooling
- Dropout regularization to prevent overfitting

## Results
- **Sensitivity (seizures caught): 99.3%**
- **Specificity (false alarms avoided): 99.5%**
- **ROC-AUC Score: 1.000**
- Only 1 missed seizure out of 149 total

## How to Run
```bash
git clone https://github.com/reddyvignesh3230-beep/Seizure-Detection
cd Seizure-Detection
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure
- `preprocess.py` — EEG signal loading and filtering
- `label_data.py` — Seizure window labeling from timestamps
- `model.py` — CNN architecture
- `train.py` — Training loop with class imbalance handling
- `evaluate.py` — Metrics, confusion matrix, ROC curve
- `app.py` — Streamlit web application

## Limitations & Ethics
This is a research prototype only. It was trained on a single patient's data 
and has not been clinically validated. A false negative in a real clinical 
setting could mean a missed seizure warning. Always consult a neurologist.
