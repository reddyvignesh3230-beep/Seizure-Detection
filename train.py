import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, random_split
from model import SeizureCNN

# Load our saved data
print("Loading data...")
windows = np.load('windows.npy')
labels = np.load('labels.npy')

print(f"Windows shape: {windows.shape}")
print(f"Labels shape: {labels.shape}")
print(f"Seizure windows: {labels.sum()} / {len(labels)}")

# Convert to PyTorch tensors
X = torch.FloatTensor(windows)
y = torch.FloatTensor(labels)

# Split into train and validation sets (80/20)
dataset = TensorDataset(X, y)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_set, val_set = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
val_loader = DataLoader(val_set, batch_size=32)

print(f"\nTraining samples: {train_size}")
print(f"Validation samples: {val_size}")

# Build model
model = SeizureCNN()

# Handle class imbalance — seizure windows are rare
pos_weight = torch.tensor([(labels == 0).sum() / (labels == 1).sum()])
print(f"\nClass weight for seizures: {pos_weight.item():.1f}x")

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)

# Training loop
print("\nStarting training...")
epochs = 40

for epoch in range(epochs):
    model.train()
    train_loss = 0
    
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        preds = model(X_batch).squeeze()
        loss = criterion(preds, y_batch)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    
    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            preds = model(X_batch).squeeze()
            val_loss += criterion(preds, y_batch).item()
    
    avg_train = train_loss / len(train_loader)
    avg_val = val_loss / len(val_loader)
    
    print(f"Epoch {epoch+1:2d}/{epochs} | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")
    scheduler.step(avg_val)
# Save the trained model
torch.save(model.state_dict(), 'seizure_model.pth')
print("\nModel saved as seizure_model.pth!")