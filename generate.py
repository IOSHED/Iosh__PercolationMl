import os
import pickle
from collections import deque

import numpy as np
from scipy.ndimage import gaussian_filter


def check_percolation(map_array):
    n = map_array.shape[0]
    if n == 0:
        return 0

    visited = np.zeros((n, n), dtype=bool)
    queue = deque()

    for i in range(n):
        if map_array[i, 0] == 1:
            queue.append((i, 0))
            visited[i, 0] = True

    while queue:
        x, y = queue.popleft()

        if y == n - 1:
            return 1

        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nx, ny = x + dx, y + dy
            if (
                0 <= nx < n
                and 0 <= ny < n
                and not visited[nx, ny]
                and map_array[nx, ny] == 1
            ):
                visited[nx, ny] = True
                queue.append((nx, ny))

    return 0


def generate_correlated_binary_map(size=50, p=0.6, correlation_strength=1.0):
    base = np.random.rand(size, size) < p

    if correlation_strength > 0:
        correlated = gaussian_filter(base.astype(float), sigma=correlation_strength)

        threshold = np.random.uniform(0.4, 0.6)
        result = (correlated > threshold).astype(int)
    else:
        result = base.astype(int)

    return result


def generate_dataset(num_samples=100000, output_dir="trainset"):
    os.makedirs(output_dir, exist_ok=True)

    size = 50
    p_range = (0.3, 0.8)
    correlation_range = (0.5, 2.5)

    X_data = []
    y_data = []

    print(f"Генерация {num_samples} samples...")

    for i in range(num_samples):
        if i % 1000 == 0:
            print(f"Сгенерировано {i}/{num_samples} samples")

        p = np.random.uniform(*p_range)
        correlation = np.random.uniform(*correlation_range)

        binary_map = generate_correlated_binary_map(size, p, correlation)

        percolates = check_percolation(binary_map)

        X_data.append(binary_map)
        y_data.append(percolates)

    X_array = np.array(X_data, dtype=np.float32)
    y_array = np.array(y_data, dtype=np.float32)

    chunk_size = 10000
    for i in range(0, num_samples, chunk_size):
        end_idx = min(i + chunk_size, num_samples)

        X_chunk = X_array[i:end_idx]
        y_chunk = y_array[i:end_idx]

        filename = f"train_data_{i // chunk_size:03d}.pkl"
        filepath = os.path.join(output_dir, filename)

        with open(filepath, "wb") as f:
            pickle.dump({"X": X_chunk, "y": y_chunk}, f)

        print(f"Сохранен {filepath} с {len(X_chunk)} samples")

    print("Генерация данных завершена!")


if __name__ == "__main__":
    generate_dataset(num_samples=100000, output_dir="trainset")
