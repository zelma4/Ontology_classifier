"""
Модуль для завантаження та використання натренованої ResNet18 моделі 
для класифікації військового транспорту. Адаптований для роботи з класичним GUI.
"""

import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import json
from typing import Dict, List, Tuple, Optional


def get_device() -> torch.device:
    """Визначає найкращий доступний пристрій для обчислень."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


class VehicleClassifierResNet:
    """Клас для класифікації військового транспорту за допомогою натренованої ResNet18 моделі."""
    
    def __init__(self, model_path: str):
        """
        Ініціалізація класифікатора.
        
        Args:
            model_path: Шлях до файлу з натренованою моделлю (.pt файл)
        """
        self.device = get_device()
        self.model = None
        self.classes = None
        self.image_size = 160
        self.transform = None
        
        if os.path.exists(model_path):
            self.load_model(model_path)
        else:
            raise FileNotFoundError(f"Модель не знайдена за шляхом: {model_path}")
    
    def load_model(self, model_path: str):
        """Завантажує натреновану ResNet18 модель."""
        try:
            # Завантажуємо checkpoint
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Отримуємо інформацію про класи та розмір зображення
            self.classes = checkpoint.get('classes', ['BMP', 'Bradley', 'Tank', 'unknown'])
            self.image_size = checkpoint.get('image_size', 160)
            
            # Створюємо ResNet18 модель
            self.model = models.resnet18(weights=None)
            
            # Налаштовуємо classifier для нашої кількості класів
            in_features = self.model.fc.in_features
            self.model.fc = nn.Linear(in_features, len(self.classes))
            
            # Завантажуємо веси моделі
            self.model.load_state_dict(checkpoint['model_state'])
            self.model.eval()
            self.model.to(self.device)
            
            # Створюємо трансформацію для інференсу
            self.transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            
            print(f"ResNet18 модель успішно завантажена на пристрій: {self.device}")
            print(f"Класи: {self.classes}")
            print(f"Розмір зображення: {self.image_size}")
            
        except Exception as e:
            raise RuntimeError(f"Помилка при завантаженні моделі: {str(e)}")
    
    def predict_image(self, image_path: str) -> Tuple[str, float, Dict[str, float]]:
        """
        Класифікує зображення транспорту.
        
        Args:
            image_path: Шлях до зображення
            
        Returns:
            Tuple з (передбачений_клас, впевненість, словник_усіх_ймовірностей)
        """
        if self.model is None:
            raise RuntimeError("Модель не завантажена")
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Зображення не знайдено: {image_path}")
        
        try:
            # Завантажуємо та обробляємо зображення
            image = Image.open(image_path).convert('RGB')
            input_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            # Виконуємо передбачення
            with torch.no_grad():
                outputs = self.model(input_tensor)
                probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            
            # Знаходимо клас з найвищою ймовірністю
            predicted_idx = int(probabilities.argmax())
            predicted_class = self.classes[predicted_idx]
            confidence = float(probabilities[predicted_idx])
            
            # Створюємо словник з усіма ймовірностями
            all_probabilities = {
                class_name: float(prob) 
                for class_name, prob in zip(self.classes, probabilities)
            }
            
            return predicted_class, confidence, all_probabilities
            
        except Exception as e:
            raise RuntimeError(f"Помилка при обробці зображення: {str(e)}")
    
    def predict_pil_image(self, pil_image: Image.Image) -> Tuple[str, float, Dict[str, float]]:
        """
        Класифікує PIL зображення.
        
        Args:
            pil_image: PIL зображення
            
        Returns:
            Tuple з (передбачений_клас, впевненість, словник_усіх_ймовірностей)
        """
        if self.model is None:
            raise RuntimeError("Модель не завантажена")
        
        try:
            # Обробляємо зображення
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            
            input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
            
            # Виконуємо передбачення
            with torch.no_grad():
                outputs = self.model(input_tensor)
                probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            
            # Знаходимо клас з найвищою ймовірністю
            predicted_idx = int(probabilities.argmax())
            predicted_class = self.classes[predicted_idx]
            confidence = float(probabilities[predicted_idx])
            
            # Створюємо словник з усіма ймовірностями
            all_probabilities = {
                class_name: float(prob) 
                for class_name, prob in zip(self.classes, probabilities)
            }
            
            return predicted_class, confidence, all_probabilities
            
        except Exception as e:
            raise RuntimeError(f"Помилка при обробці зображення: {str(e)}")


def test_model():
    """Тестова функція для перевірки роботи моделі."""
    try:
        # Шлях до моделі
        model_path = "../3/artifacts_resnet18_finetune/model_best.pt"
        
        # Створюємо класифікатор
        classifier = VehicleClassifierResNet(model_path)
        
        print("Модель успішно завантажена!")
        print(f"Класи: {classifier.classes}")
        print(f"Пристрій: {classifier.device}")
            
    except Exception as e:
        print(f"Помилка при тестуванні: {e}")


if __name__ == "__main__":
    test_model()
