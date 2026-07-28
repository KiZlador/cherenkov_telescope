import os
import sys
import glob
import pickle
import numpy as np

def setup_environment(local_data_path='../data', local_results_path='../results', local_src_path='..'):
    """
    Автоматическое определение среды выполнения (Kaggle vs Local) 
    и настройка путей к данным, исходникам и результатам.
    """
    env = {}
    
    if os.path.exists('/kaggle/input'):
        print("Запуск на Kaggle!")
        env['IS_KAGGLE'] = True
        
        possible_paths = glob.glob('/kaggle/input/**/taiga607_st2b', recursive=True)
        if possible_paths:
            env['DATA_PATH'] = os.path.dirname(possible_paths[0])
            env['SRC_PATH'] = os.path.dirname(env['DATA_PATH']) 
        else:
            print("Файл taiga607_st2b не найден, используются пути по умолчанию")
            env['DATA_PATH'] = '/kaggle/input'
            env['SRC_PATH'] = '/kaggle/input'
            
        env['RESULTS_PATH'] = '/kaggle/working/results'
        
    else:
        print("Локальный запуск")
        env['IS_KAGGLE'] = False
        env['DATA_PATH'] = local_data_path
        env['RESULTS_PATH'] = local_results_path
        env['SRC_PATH'] = local_src_path

    abs_src_path = os.path.abspath(env['SRC_PATH'])
    if abs_src_path not in sys.path:
        sys.path.insert(0, abs_src_path)
        
    os.makedirs(env['RESULTS_PATH'], exist_ok=True)
    
    print(f"Среда настроена:")
    print(f"   SRC_PATH: {env['SRC_PATH']}")
    print(f"   DATA_PATH: {env['DATA_PATH']}")
    print(f"   RESULTS_PATH: {env['RESULTS_PATH']}")
    
    return env


def save_artifacts(results_dict, models_dict, filename, results_path):
    """
    Универсальная функция сохранения метрик и весов моделей.
    """
    import torch
    
    models_dir = os.path.join(results_path, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    for name, model in models_dict.items():
        if model is not None:
            model_path = os.path.join(models_dir, f"{name}.pth")
            try:
                torch.save(model.state_dict(), model_path)
                if name in results_dict:
                    results_dict[name]['model_path'] = model_path
            except Exception:
                model_path_pkl = os.path.join(models_dir, f"{name}.pkl")
                with open(model_path_pkl, 'wb') as f:
                    pickle.dump(model, f)
                if name in results_dict:
                    results_dict[name]['model_path'] = model_path_pkl

    final_path = os.path.join(results_path, filename)
    with open(final_path, 'wb') as f:
        pickle.dump(results_dict, f)
        
    print(f"Артефакты сохранены в {final_path}")
    return final_path


class PyTorchModelWrapper:
    """Wrapper для PyTorch модели, совместимый со sklearn интерфейсом."""
    def __init__(self, model, device):
        self.model = model
        self.device = device
    
    def predict_proba(self, X):
        """Возвращает вероятности в формате sklearn (N, 2)"""
        import torch
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        with torch.no_grad():
            probs = self.model(X_tensor).cpu().numpy().flatten()
        return np.column_stack([1 - probs, probs])
    
    def predict(self, X, threshold=0.5):
        """Возвращает бинарные предсказания"""
        proba = self.predict_proba(X)
        return (proba[:, 1] >= threshold).astype(int)