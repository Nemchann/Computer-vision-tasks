import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class MushroomDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        root_dir: путь к папке train/val/test
        transform: трансформации для изображений
        """
        self.root_dir = root_dir
        self.transform = transform
        self.classes = sorted(os.listdir(root_dir))  # Автоматически найдет твои 22 папки
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        self.images = []
        self.labels = []

        # Рекурсивный обход папок для поиска всех поддерживаемых форматов
        supported_formats = {'.png', '.jpg', '.jpeg', '.webp'}

        for class_name in self.classes:
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue

            for img_name in os.listdir(class_dir):
                ext = os.path.splitext(img_name)[1].lower()
                if ext in supported_formats:
                    self.images.append(os.path.join(class_dir, img_name))
                    self.labels.append(self.class_to_idx[class_name])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert('RGB')  # Конвертация в RGB (важно для WebP с альфа-каналом)

        if self.transform:
            image = self.transform(image)

        label = self.labels[idx]
        return image, label


# Пример использования трансформаций
def get_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),  # Аугментация
        transforms.ColorJitter(brightness=0.2),  # Аугментация
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])