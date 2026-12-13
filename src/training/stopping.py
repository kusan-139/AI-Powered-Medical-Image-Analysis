"""Serializable validation stopping state; budgets are not convergence."""
from dataclasses import dataclass,asdict
import math

@dataclass
class EarlyStopping:
    patience:int=8
    min_delta:float=.002
    min_epochs:int=6
    direction:str='max'
    best:float|None=None
    best_epoch:int=0
    bad_epochs:int=0
    def update(self,metric,epoch):
        if not math.isfinite(metric): raise FloatingPointError('Nonfinite validation metric')
        improved=self.best is None or (metric-self.best if self.direction=='max' else self.best-metric)>self.min_delta
        if improved:
            self.best=metric; self.best_epoch=epoch; self.bad_epochs=0
        elif epoch>=self.min_epochs: self.bad_epochs+=1
        return improved,epoch>=self.min_epochs and self.bad_epochs>=self.patience
    def state_dict(self): return asdict(self)
