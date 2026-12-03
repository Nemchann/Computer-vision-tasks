import torch
import torch.nn as nn
from torchvision import models


class MushroomClassifier(nn.Module):
    """
    Классификатор грибов на базе ResNet18.
    Реализует требования практической работы:
    - Загрузка/сохранение чекпоинтов
    - Отображение информации о модели
    - Классификация изображений
    """

    def __init__(self, num_classes=22, pretrained=True):
        super(MushroomClassifier, self).__init__()

        # Загружаем базовую архитектуру ResNet18
        self.base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)

        # Замораживаем ранние слои (опционально, можно разморозить все для fine-tuning)
        for param in self.base_model.parameters():
            param.requires_grad = True

        # Заменяем последний полносвязный слой под наши 22 класса
        num_features = self.base_model.fc.in_features
        self.base_model.fc = nn.Sequential(
            nn.Dropout(0.3),  # Регуляризация против переобучения
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

        self.num_classes = num_classes

    def forward(self, x):
        return self.base_model(x)

    def save_checkpoint(self, path, epoch, optimizer_state=None, loss=None):
        """Сохраняет состояние модели в формате чекпоинта"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.state_dict(),
            'optimizer_state_dict': optimizer_state,
            'loss': loss,
            'num_classes': self.num_classes
        }
        torch.save(checkpoint, path)
        print(f"✅ Чекпоинт сохранен: {path} (Эпоха {epoch})")

    def load_checkpoint(self, path):
        """Загружает состояние модели из чекпоинта"""
        checkpoint = torch.load(path, map_location=torch.device('cpu'))
        self.load_state_dict(checkpoint['model_state_dict'])
        print(f"📂 Загружен чекпоинт: {path}")
        print(f"   Эпоха обучения: {checkpoint['epoch']}")
        print(f"   Loss: {checkpoint.get('loss', 'N/A')}")
        return checkpoint

    def get_model_info(self):
        """Возвращает подробную информацию о модели (требование методички)"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        info = {
            "Архитектура": "ResNet18 + Custom FC Head",
            "Количество классов": self.num_classes,
            "Всего параметров": f"{total_params:,}",
            "Обучаемых параметров": f"{trainable_params:,}",
            "Размер входа": "224x224 RGB",
            "Функция активации выхода": "Softmax (при инференсе)"
        }
        return info