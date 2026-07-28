import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

from .hex_grid import plot_hex_event

"""
Модуль для оценки качества моделей, расчета метрик и визуализации результатов.
"""

def evaluate_model(model, X_data, y_data, dataset_name="", threshold=0.5):
    """
    Оценивает модель на заданных данных, выводит метрики в консоль и возвращает их.
    
    Args:
        model: Обученная модель, имеющая метод predict_proba.
        X_data: Матрица признаков.
        y_data: Истинные бинарные метки.
        dataset_name (str, optional): Название выборки (например, "TRAIN", "TEST") 
                                      для красивого вывода.
        threshold (float, optional): Порог для бинаризации вероятностей. По умолчанию 0.5.
        
    Returns:
        tuple: (metrics_dict, y_pred_proba, y_pred)
            - metrics_dict (dict): Словарь с метриками (accuracy, precision, recall, f1, roc_auc).
            - y_pred_proba (np.ndarray): Массив предсказанных вероятностей.
            - y_pred (np.ndarray): Массив бинарных предсказаний.
    """
    y_pred_proba = model.predict_proba(X_data)[:, 1]
    y_pred = (y_pred_proba >= threshold).astype(int)

    metrics = {
        'accuracy': accuracy_score(y_data, y_pred),
        'precision': precision_score(y_data, y_pred),
        'recall': recall_score(y_data, y_pred),
        'f1': f1_score(y_data, y_pred),
        'roc_auc': roc_auc_score(y_data, y_pred_proba)
    }

    print(f"{dataset_name}:")
    for name, value in metrics.items():
        print(f"  {name:12s}: {value:.4f}")

    return metrics, y_pred_proba, y_pred


def plot_confusion_matrix(y_true, y_pred, labels=None, title="", ax=None):
    """
    Строит и отображает матрицу ошибок (Confusion Matrix).
    
    Args:
        y_true: Истинные метки.
        y_pred: Предсказанные метки.
        labels (list, optional): Названия классов для осей.
        title (str, optional): Заголовок графика.
        ax (matplotlib.axes.Axes, optional): Объект Axes для рисования.
                                             Если None, создается новый figure.
    
    Returns:
        np.ndarray: Матрица ошибок.
    """
    if labels is None:
        labels = ['Протон', 'Гамма']

    cm = confusion_matrix(y_true, y_pred)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel('Предсказанный класс')
    ax.set_ylabel('Истинный класс')
    ax.set_title(title)
    
    if ax is None:  # Только если создавали новый figure
        plt.tight_layout()
        plt.show()

    return cm


def plot_classification_examples(events, labels, y_pred, n_examples=2, model_name=""):
    """
    Отрисовывает примеры классификации, разбитые по категориям:
    True Positive, True Negative, False Positive, False Negative.
    
    Args:
        events (list): Список событий (сначала гамма, потом протоны).
        labels (np.ndarray): Истинные метки.
        y_pred (np.ndarray): Предсказанные метки.
        n_examples (int, optional): Количество примеров для каждой категории.
        model_name (str, optional): Название модели для отображения в заголовке.
    """
    gamma_true = np.where((labels == 1))[0]
    prot_true = np.where((labels == 0))[0]

    gamma_correct = gamma_true[y_pred[gamma_true] == 1]
    gamma_wrong = gamma_true[y_pred[gamma_true] == 0]
    prot_correct = prot_true[y_pred[prot_true] == 0]
    prot_wrong = prot_true[y_pred[prot_true] == 1]

    fig, axes = plt.subplots(2, 2, figsize=(14, 14))

    panels = [
        (gamma_correct, axes[0, 0], "Гамма → Гамма (верно)", "green"),
        (gamma_wrong, axes[0, 1], "Гамма → Протон (ошибка)", "red"),
        (prot_wrong, axes[1, 0], "Протон → Гамма (ошибка)", "red"),
        (prot_correct, axes[1, 1], "Протон → Протон (верно)", "green"),
    ]

    for indices, ax, title, color in panels:
        if len(indices) >= n_examples:
            idx = indices[0]
        else:
            idx = indices[0] if len(indices) > 0 else 0

        evt = events[idx]
        plot_hex_event(evt, ax, title=title)
        ax.set_title(title, color=color, fontweight='bold')

    # Добавляем название модели в общий заголовок
    if model_name:
        plt.suptitle(f'Модель: {model_name}', fontsize=16, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    plt.show()


def compare_models(results_dict):
    """
    Сравнивает метрики нескольких моделей и возвращает сводную таблицу.
    
    Args:
        results_dict (dict): Словарь вида:
            {'ModelName': {'train': metrics_dict, 'test': metrics_dict}}
            
    Returns:
        pd.DataFrame: Сводная таблица (DataFrame) с колонками: 
                      Модель, Выборка, Accuracy, Precision, Recall, F1, ROC-AUC.
    """
    rows = []
    for model_name, data in results_dict.items():
        for split in ['train', 'val', 'test']:
            if split in data:
                m = data[split]
                rows.append({
                    'Модель': model_name,
                    'Выборка': split,
                    'Accuracy': m['accuracy'],
                    'Precision': m['precision'],
                    'Recall': m['recall'],
                    'F1': m['f1'],
                    'ROC-AUC': m['roc_auc'],
                })

    df = pd.DataFrame(rows)
    return df