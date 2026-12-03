import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

# Добавляем корень проекта в sys.path, чтобы импорты работали из любой папки
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Теперь импорты будут работать корректно
from src.dataset_loader import MushroomDataset, get_transforms
from src.model import MushroomClassifier


def train_model(
        data_dir='data',  # Относительно корня проекта
        num_classes=22,
        batch_size=32,
        num_epochs=20,
        lr=0.001,
        checkpoint_dir='checkpoints'
):
    """
    Основной цикл обучения модели грибов.
    """

    # 1. Настройка путей (исправление ошибки FileNotFoundError)
    # Получаем абсолютный путь к корню проекта (на уровень выше src/)
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    abs_data_dir = os.path.join(project_root, data_dir)
    abs_checkpoint_dir = os.path.join(project_root, checkpoint_dir)

    if not os.path.exists(abs_data_dir):
        raise FileNotFoundError(f"Папка с данными не найдена: {abs_data_dir}")

    print(f"📂 Корень проекта: {project_root}")
    print(f"📂 Путь к данным: {abs_data_dir}")

    # 2. Настройка устройства для Intel Arc
    device = torch.device('cpu')
    try:
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"🖥️ Найдено CUDA устройство: {torch.cuda.get_device_name(0)}")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
            print("🖥️ Найдено MPS устройство (Apple Silicon)")
        else:
            # Для Intel Arc на Windows часто используется CPU или DirectML
            # Если у тебя установлен torch-directml, можно попробовать:
            # import torch_directml; device = torch_directml.device()
            print("⚠️ CUDA/MPS не найдены. Используем CPU (или убедись, что настроен DirectML/Vulkan)")
    except Exception as e:
        print(f"⚠️ Ошибка при определении устройства: {e}. Используем CPU.")

    print(f"✅ Итоговое устройство: {device}")

    # 3. Загрузка данных
    train_transform = get_transforms()
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    train_dataset = MushroomDataset(os.path.join(abs_data_dir, 'train'), transform=train_transform)
    val_dataset = MushroomDataset(os.path.join(abs_data_dir, 'val'), transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=0)  # num_workers=0 для стабильности на Windows
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"📊 Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")

    # 4. Инициализация
    model = MushroomClassifier(num_classes=num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    os.makedirs(abs_checkpoint_dir, exist_ok=True)

    # 5. Цикл обучения
    best_val_loss = float('inf')

    for epoch in range(1, num_epochs + 1):
        # --- TRAIN ---
        model.train()
        running_loss, correct_train, total_train = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

        train_loss = running_loss / len(train_dataset)
        train_acc = 100 * correct_train / total_train

        # --- VAL ---
        model.eval()
        val_running_loss, correct_val, total_val = 0.0, 0, 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

        val_loss = val_running_loss / len(val_dataset)
        val_acc = 100 * correct_val / total_val

        print(f"Epoch [{epoch}/{num_epochs}] "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")

        # 6. Сохранение чекпоинтов
        if epoch % 5 == 0 or val_loss < best_val_loss:
            is_best = val_loss < best_val_loss
            if is_best: best_val_loss = val_loss

            filename = "best_checkpoint.pth" if is_best else f"checkpoint_epoch_{epoch}.pth"
            full_path = os.path.join(abs_checkpoint_dir, filename)
            model.save_checkpoint(full_path, epoch, optimizer.state_dict(), val_loss)

    print("✅ Обучение завершено!")
    return model


if __name__ == "__main__":
    trained_model = train_model()