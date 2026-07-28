import numpy as np
import torch
from torch.utils.data import TensorDataset

"""
Модуль для преобразования событий в 2D изображения и датасеты PyTorch.
"""

def event_to_image(event, radius=13):
    """
    Преобразует одно событие в 2D numpy массив (изображение).
    
    Args:
        event (dict): Словарь с данными события.
        radius (int, optional): Радиус сетки. По умолчанию 13.
        
    Returns:
        np.ndarray: Изображение размера (2*radius+1, 2*radius+1) с dtype float32.
    """
    side = 2 * radius + 1
    img = np.zeros((side, side), dtype=np.float32)
    for p in event['pixels']:
        r = p['row'] + radius
        c = p['col'] + radius
        if 0 <= r < side and 0 <= c < side:
            img[r, c] = p['amplitude']
    return img


def events_to_images(events, log_transform=True, normalize=True):
    """
    Преобразует список событий в батч изображений.
    
    Args:
        events (list): Список событий.
        log_transform (bool, optional): Применить логарифмирование амплитуд.
        normalize (bool, optional): Нормализовать изображения (привести к нулевому среднему).
        
    Returns:
        np.ndarray: Батч размера (N, H, W).
    """
    images = []
    for evt in events:
        img = event_to_image(evt)
        if log_transform:
            img = np.log10(img + 1.0)
        if normalize:
            mean = img.mean()
            std = img.std()
            if std > 0:
                img = (img - mean) / std
            else:
                img = img - mean
        images.append(img)
    return np.array(images, dtype=np.float32)


def events_to_pytorch_dataset(events, labels, log_transform=True, normalize=True):
    """
    Создает PyTorch TensorDataset из событий и меток для обучения нейросетей.
    
    Args:
        events (list): Список событий.
        labels (list): Список меток (0 или 1).
        
    Returns:
        torch.utils.data.TensorDataset: Датасет, где X имеет форму (1, 27, 27), 
        
    """
    images = events_to_images(events, log_transform=log_transform, normalize=normalize)
    X = torch.tensor(images).unsqueeze(1)
    y = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)
    return TensorDataset(X, y)