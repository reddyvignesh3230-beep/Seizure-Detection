import torch
import torch.nn as nn

class SeizureCNN(nn.Module):
    def __init__(self, n_channels=23, seq_len=1280):
        super(SeizureCNN, self).__init__()
        
        # Block 1: detect basic patterns in the signal
        self.conv1 = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        
        # Block 2: detect more complex patterns
        self.conv2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        
        # Block 3: detect seizure signatures
        self.conv3 = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return self.classifier(x)

# Test the model works
model = SeizureCNN()
dummy = torch.randn(8, 23, 1280)
out = model(dummy)
print(f"Model built successfully!")
print(f"Input shape: {dummy.shape}")
print(f"Output shape: {out.shape}")
print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")