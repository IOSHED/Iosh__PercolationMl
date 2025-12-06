import os
import pickle

import numpy as np
import torch

from train import Percolation


def load_model(model_path, device):
    model = Percolation(input_size=50).to(device)

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Модель загружена из {model_path}")
    if "accuracy" in checkpoint:
        print(f"Точность модели при обучении: {checkpoint['accuracy']:.2f}%")

    return model


def predict_test_data():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используется устройство: {device}")

    model_path = "weights/best_model.pth"
    if not os.path.exists(model_path):
        model_path = "weights/final_model.pth"

    model = load_model(model_path, device)

    test_file = "dataset//Xtest.pickle"
    if not os.path.exists(test_file):
        print(f"Ошибка: файл {test_file} не найден!")
        return

    print("Загрузка тестовых данных...")
    with open(test_file, "rb") as f:
        X_test = pickle.load(f)

    print(f"Загружено {len(X_test)} тестовых samples")

    predictions = []
    batch_size = 256

    with torch.no_grad():
        for i in range(0, len(X_test), batch_size):
            batch_data = X_test[i : i + batch_size]
            batch_tensor = (
                torch.tensor(batch_data, dtype=torch.float32).unsqueeze(1).to(device)
            )

            batch_pred = model(batch_tensor).squeeze().cpu().numpy()
            batch_labels = (batch_pred > 0.5).astype(int)

            predictions.extend(batch_labels)

            if (i // batch_size) % 10 == 0:
                print(
                    f"Обработано {min(i + batch_size, len(X_test))}/{len(X_test)} samples"
                )

    output_file = "predictions.csv"
    with open(output_file, "w") as f:
        f.write("id,label\n")
        for i, label in enumerate(predictions):
            f.write(f"{i},{label}\n")

    print(f"Предсказания сохранены в {output_file}")

    unique, counts = np.unique(predictions, return_counts=True)
    stats = dict(zip(unique, counts))
    print(f"Статистика: {stats}")
    print(
        f"Процент перколяционных карт: {stats.get(1, 0) / len(predictions) * 100:.2f}%"
    )


if __name__ == "__main__":
    predict_test_data()
