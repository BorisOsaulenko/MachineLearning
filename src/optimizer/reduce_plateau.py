import numpy as np
from src.lr_scheduler.scheduler import LRScheduler


class ReducePlateau(LRScheduler):
    def __init__(self, initial_lr: np.float64, patience: int = 5, factor: float = 0.5, min_lr: np.float64 = np.float64(1e-10)) -> None:
        self.initial_lr = initial_lr
        self.current_lr = initial_lr
        self.patience = patience
        self.factor = factor
        self.min_lr = min_lr
        
        self.best_loss = np.inf
        self.epochs_without_improvement = 0
    
    def get_learning_rate(self, epoch: int) -> np.float64:
        return np.float64(self.current_lr)
    
    def register_validation_loss(self, loss: np.float64) -> None:
        super().register_validation_loss(loss)
        
        if loss < self.best_loss:
            self.best_loss = loss
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
        
        if self.epochs_without_improvement >= self.patience:
            self.current_lr = np.maximum(self.current_lr * self.factor, self.min_lr)
            self.epochs_without_improvement = 0
