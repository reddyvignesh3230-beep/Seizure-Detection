import torch
import numpy as np
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
import matplotlib.pyplot as plt
from model import SeizureCNN

# Load data
print("Loading data...")
windows = np.load('windows.npy')
labels = np.load('labels.npy')

# Load trained model
model = SeizureCNN()
model.load_state_dict(torch.load('seizure_model.pth'))
model.eval()

# Run predictions
X = torch.FloatTensor(windows)
with torch.no_grad():
    probs = model(X).squeeze().numpy()

preds = (probs > 0.5).astype(int)

# Results
print("\n=== Classification Report ===")
print(classification_report(labels, preds,
                            target_names=["Normal", "Seizure"]))

cm = confusion_matrix(labels, preds)
print("=== Confusion Matrix ===")
print(f"True Negatives  (Normal correctly identified): {cm[0,0]}")
print(f"False Positives (Normal flagged as seizure):   {cm[0,1]}")
print(f"False Negatives (Seizure missed!):             {cm[1,0]}")
print(f"True Positives  (Seizure correctly caught):    {cm[1,1]}")

sensitivity = cm[1,1] / (cm[1,0] + cm[1,1])
specificity = cm[0,0] / (cm[0,0] + cm[0,1])
print(f"\nSensitivity (seizures caught): {sensitivity:.1%}")
print(f"Specificity (false alarms avoided): {specificity:.1%}")
print(f"ROC-AUC Score: {roc_auc_score(labels, probs):.3f}")

# Plot ROC curve
fpr, tpr, _ = roc_curve(labels, probs)
plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, color='crimson',
         label=f"AUC = {roc_auc_score(labels, probs):.3f}")
plt.plot([0,1],[0,1],'--', color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("Sensitivity (True Positive Rate)")
plt.title("Seizure Detection ROC Curve")
plt.legend()
plt.savefig("roc_curve.png")
plt.show()
print("\nROC curve saved as roc_curve.png!")