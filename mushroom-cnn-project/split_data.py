import os
import shutil
import random
from pathlib import Path


def split_dataset(source_dir, train_ratio=0.8, val_ratio=0.1):
    """
    Автоматически разделяет датасет на train/val/test
    source_dir: путь к папке, где сейчас все картинки (например, data/full_dataset)
    """
    classes = sorted(os.listdir(source_dir))

    for cls in classes:
        cls_path = os.path.join(source_dir, cls)
        if not os.path.isdir(cls_path):
            continue

        images = [f for f in os.listdir(cls_path)
                  if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
        random.shuffle(images)

        n = len(images)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        # Создаем целевые папки
        for subset, imgs in [('train', images[:n_train]),
                             ('val', images[n_train:n_train + n_val]),
                             ('test', images[n_train + n_val:])]:
            dest_dir = os.path.join('data', subset, cls)
            os.makedirs(dest_dir, exist_ok=True)

            for img in imgs:
                src = os.path.join(cls_path, img)
                dst = os.path.join(dest_dir, img)
                # Используем move, чтобы не дублировать 7000 файлов на диске
                shutil.move(src, dst)

        print(f"✅ {cls}: Train={n_train}, Val={n_val}, Test={n - n_train - n_val}")


# Запуск
split_dataset('data/train')