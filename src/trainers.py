import numpy as np
from sklearn.metrics import roc_auc_score

def train_model(
    model,
    train_data,
    val_data,
    model_type='sklearn',
    hyperparams=None,
    patience=10,
    max_epochs=100,
    device='cpu',
    criterion=None,
    optimizer=None
):
    """
    Универсальная функция обучения моделей.
    
    Args:
        model: Обучаемая модель
        train_data: Обучающие данные (X, y для sklearn; DataLoader для pytorch/pyg)
        val_data: Валидационные данные
        model_type: Тип модели ('sklearn', 'pytorch', 'pyg')
        hyperparams: Словарь гиперпараметров {'lr': ..., 'weight_decay': ...}
        patience: Patience для Early Stopping
        max_epochs: Максимальное количество эпох
        device: 'cpu' или 'cuda'
        criterion: Функция потерь (для pytorch/pyg)
        optimizer: Оптимизатор (для pytorch/pyg, если не передан - создастся автоматически)
        
    Returns:
        trained_model: Обученная модель
        history: Словарь {'train_loss': [], 'val_auc': []}
    """
    if hyperparams is None:
        hyperparams = {}
        
    if model_type == 'sklearn':
        return _train_sklearn(model, train_data, val_data)
    elif model_type == 'pytorch':
        return _train_pytorch(model, train_data, val_data, hyperparams, patience, max_epochs, device, criterion, optimizer)
    elif model_type == 'pyg':
        return _train_pyg(model, train_data, val_data, hyperparams, patience, max_epochs, device, criterion, optimizer)
    else:
        raise ValueError(f"Неизвестный тип модели: {model_type}. Допустимые: 'sklearn', 'pytorch', 'pyg'")


def _train_sklearn(model, train_data, val_data):
    """Обучение sklearn-моделей (LogReg, CatBoost, MLP)"""
    X_train, y_train = train_data
    X_val, y_val = val_data
    
    model.fit(X_train, y_train)
    
    # Вычисляем метрики для валидации, чтобы вернуть консистентный history
    if hasattr(model, 'predict_proba'):
        val_probs = model.predict_proba(X_val)[:, 1]
    else:
        val_probs = model.predict(X_val)
        
    val_auc = roc_auc_score(y_val, val_probs)
    
    # Возвращаем фиктивный history, чтобы не ломать унифицированные графики
    history = {'train_loss': [0.0], 'val_auc': [val_auc]}
    
    return model, history


def _train_pytorch(model, train_loader, val_loader, hyperparams, patience, max_epochs, device, criterion, optimizer):
    """Обучение PyTorch моделей (CNN, ViT)"""
    import torch
    import torch.nn as nn
    import torch.optim as optim
    
    if criterion is None:
        criterion = nn.BCELoss()
    if optimizer is None:
        optimizer = optim.Adam(
            model.parameters(),
            lr=hyperparams.get('lr', 1e-3),
            weight_decay=hyperparams.get('weight_decay', 1e-4)
        )
        
    model.to(device)
    return _generic_dl_train(model, train_loader, val_loader, criterion, optimizer, device, patience, max_epochs, is_pyg=False)


def _train_pyg(model, train_loader, val_loader, hyperparams, patience, max_epochs, device, criterion, optimizer):
    """Обучение PyG моделей (GCN, GAT)"""
    import torch
    import torch.nn as nn
    import torch.optim as optim
    
    if criterion is None:
        criterion = nn.BCELoss()
    if optimizer is None:
        optimizer = optim.Adam(
            model.parameters(),
            lr=hyperparams.get('lr', 1e-3),
            weight_decay=hyperparams.get('weight_decay', 1e-4)
        )
        
    model.to(device)
    return _generic_dl_train(model, train_loader, val_loader, criterion, optimizer, device, patience, max_epochs, is_pyg=True)


def _generic_dl_train(model, train_loader, val_loader, criterion, optimizer, device, patience, max_epochs, is_pyg=False):
    """
    Внутренний унифицированный цикл обучения для PyTorch и PyG.
    """
    import torch
    
    best_val_auc = 0.0
    best_model_state = None
    patience_counter = 0
    history = {'train_loss': [], 'val_auc': []}
    
    for epoch in range(max_epochs):
        # --- TRAIN ---
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            
            if is_pyg:
                batch = batch.to(device)
                out = model(batch.x, batch.edge_index, batch.batch)
                target = batch.y.unsqueeze(1)
            else:
                X_batch, y_batch = batch
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                out = model(X_batch)
                target = y_batch
                
            loss = criterion(out, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        avg_train_loss = train_loss / len(train_loader)
        
        # --- VAL ---
        model.eval()
        val_probs = []
        val_labels = []
        with torch.no_grad():
            for batch in val_loader:
                if is_pyg:
                    batch = batch.to(device)
                    out = model(batch.x, batch.edge_index, batch.batch)
                    val_probs.extend(out.cpu().numpy().flatten())
                    val_labels.extend(batch.y.cpu().numpy().flatten())
                else:
                    X_batch, y_batch = batch
                    X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                    out = model(X_batch)
                    val_probs.extend(out.cpu().numpy().flatten())
                    val_labels.extend(y_batch.cpu().numpy().flatten())
                    
        # Защита от ошибок, если в батче только один класс
        try:
            val_auc = roc_auc_score(val_labels, val_probs)
        except ValueError:
            val_auc = 0.0
            
        history['train_loss'].append(avg_train_loss)
        history['val_auc'].append(val_auc)
        
        # --- EARLY STOPPING ---
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  → Early stopping at epoch {epoch+1}")
                break
                
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        
    return model, history