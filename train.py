import os
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset


class PercolationDataset(Dataset):
    """Датасет для загрузки данных из папки"""

    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.data_files = list(self.data_dir.glob("*.pkl"))
        self.all_data = self._load_all_data()

    def _load_all_data(self):
        """Загрузка всех данных из файлов"""
        X_data = []
        y_data = []

        print("Загрузка данных для обучения...")
        for file_path in self.data_files:
            with open(file_path, "rb") as f:
                data = pickle.load(f)
                X_data.append(data["X"])
                y_data.append(data["y"])
            print(f"Загружен {file_path}")

        X = np.concatenate(X_data, axis=0)
        y = np.concatenate(y_data, axis=0)

        print(f"Всего загружено {len(X)} samples")
        return X, y

    def __len__(self):
        return len(self.all_data[0])

    def __getitem__(self, idx):
        X, y = self.all_data
        return torch.tensor(X[idx]).unsqueeze(0), torch.tensor(y[idx]).float()


class Percolation(nn.Module):
    def __init__(self, input_size=50):
        super().__init__()
        self.conv_layers = nn.Sequential(
            # 50x50 -> 25x25
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # 25x25 -> 12x12
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # 12x12 -> 6x6
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # 6x6 -> 3x3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, input_size, input_size)
            conv_output = self.conv_layers(dummy_input)
            conv_output_size = conv_output.view(1, -1).shape[1]

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_output_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.conv_layers(x)
        return self.classifier(x)


def train_model():
    os.makedirs("weights", exist_ok=True)

    dataset = PercolationDataset("trainset")
    train_loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используется устройство: {device}")

    model = Percolation(input_size=50).to("cuda")
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    num_epochs = 30
    best_accuracy = 0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            outputs = model(data).squeeze()
            loss = criterion(outputs, target)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            predicted = (outputs > 0.5).float()
            total += target.size(0)
            correct += (predicted == target).sum().item()

            if batch_idx % 100 == 0:
                print(
                    f"Epoch: {epoch+1}/{num_epochs}, Batch: {batch_idx}, Loss: {loss.item():.4f}"
                )

        scheduler.step()

        accuracy = 100 * correct / total
        avg_loss = running_loss / len(train_loader)

        print(
            f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%"
        )

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "accuracy": accuracy,
                    "loss": avg_loss,
                },
                "weights/best_model.pth",
            )
            print(f"Новая лучшая модель сохранена с точностью {accuracy:.2f}%")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        "weights/final_model.pth",
    )

    print(f"Обучение завершено! Лучшая точность: {best_accuracy:.2f}%")


if __name__ == "__main__":
    train_model()
