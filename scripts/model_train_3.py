
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np

# Définir le modèle CNN
class CropHealthCNN(nn.Module):
    def __init__(self):
        super(CropHealthCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64*16*16, 128)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 64*16*16)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Préparer les données
class CropHealthDataset(Dataset):
    def __init__(self, data_path):
        self.data = np.load(data_path)
        self.labels = np.random.randint(0, 2, size=len(self.data))  # Placeholder for binary labels (0 or 1)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.tensor(self.data[idx], dtype=torch.float32).unsqueeze(0), torch.tensor(self.labels[idx], dtype=torch.long)

# Charger le dataset
dataset = CropHealthDataset('data/patches.npy')
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# Initialiser le modèle
model = CropHealthCNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Entraîner le modèle
for epoch in range(10):
    for i, (inputs, labels) in enumerate(dataloader):
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    print(f'Epoch {epoch+1}, Loss: {loss.item()}')

# Sauvegarder le modèle
torch.save(model.state_dict(), 'models/cnn_crop_health.pth')
