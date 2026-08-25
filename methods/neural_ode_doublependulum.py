import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple, List, Optional
import logging, random
import time
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from pathlib import Path
from tqdm import tqdm
from typing import Tuple, List, Optional


class RK4Solver:
    @staticmethod
    def solve(func: nn.Module, t: float, dt: float, y: torch.Tensor) -> torch.Tensor:
        """Runge-Kutta 4th order solver."""
        k1 = dt * func(t, y)
        k2 = dt * func(t + dt/2, y + k1/2)
        k3 = dt * func(t + dt/2, y + k2/2)
        k4 = dt * func(t + dt, y + k3)
        return (k1 + 2*k2 + 2*k3 + k4) / 6

class NeuralODE(nn.Module):
    def __init__(self, func: nn.Module):
        super().__init__()
        self.func = func

    def forward(self, y0: torch.Tensor, t: torch.Tensor, solver: RK4Solver, training: bool = True) -> torch.Tensor:
        solution = torch.empty(len(t), *y0.shape, dtype=y0.dtype, device=y0.device)
        solution[0] = y0

        if training:
            # Assume y0 has shape (batch, ...)
            for i in range(y0.shape[0]):
                y_current = y0[i]
                for j in range(1, len(t)):
                    t0, t1 = t[j-1, i], t[j, i]
                    dy = solver.solve(self.func, t0, t1 - t0, y_current)
                    y_current = y_current + dy
                    solution[j, i] = y_current
        else:
            y_current = y0
            for j in range(1, len(t)):
                t0, t1 = t[j-1], t[j]
                dy = solver.solve(self.func, t0, t1 - t0, y_current)
                y_current = y_current + dy
                solution[j] = y_current

        return solution

class ODEFunc(nn.Module):
    def __init__(self, input_dim, hidden_dim: int = 128):  # hidden_dim를 128로 증가
        super().__init__()
        output_dim = input_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim)
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.1)
                nn.init.zeros_(m.bias)

    def forward(self, t: float, y: torch.Tensor) -> torch.Tensor:
        return self.net(y)





class DataLoader:
    @staticmethod
    def load_data(data_path, dynamic_index_to_use, uniform: bool = True) -> Tuple[torch.Tensor, ...]:
        data_path = Path(data_path)
        
        def load_and_process(prefix: str) -> Tuple[torch.Tensor, torch.Tensor]:
            time = np.loadtxt(data_path / f'input_{prefix}.txt',skiprows=1,)
            data = np.loadtxt(data_path / f'output_{prefix}.txt',skiprows=1,)

            
            time = torch.tensor(time.reshape(-1, 1), dtype=torch.float32)
            data = torch.tensor(data, dtype=torch.float32)
            
            combined = torch.cat((time, data), dim=1)
            sorted_data = combined[combined[:, 0].argsort()]
            return sorted_data[:, 0], sorted_data[:, dynamic_index_to_use]

        time_train, data_train = load_and_process("train")
        time_test, data_test = load_and_process("test")
        time_valid, data_valid = load_and_process("valid")

        return time_train, time_test, time_valid, data_train, data_test, data_valid

    @staticmethod
    def get_batch(data: torch.Tensor, time: torch.Tensor, batch_size: int = 32, batch_time: int = 20) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        data_length = len(data) - batch_time
        start_indices = np.random.choice(data_length, batch_size, replace=False)
        
        batch_y0 = data[start_indices]
        batch_t = time[:batch_time]
        batch_y = torch.stack([data[idx:idx+batch_time] for idx in start_indices], dim=1)
        
        return batch_y0, batch_t, batch_y





class Trainer:
    def __init__(self, model: NeuralODE, optimizer: torch.optim.Optimizer, save_path: str):
        self.model = model
        self.optimizer = optimizer
        self.save_path = Path(save_path)
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        
    def train(self, data_train: torch.Tensor, time_train: torch.Tensor, 
              data_valid: torch.Tensor, time_valid: torch.Tensor, 
              num_epochs: int = 2000, batch_size: int=32, batch_time: int=20) -> List[float]:
        best_valid_loss = float('inf')
        loss_history = []
        
        for iter in tqdm(range(num_epochs + 1)):
            self.optimizer.zero_grad()
            # batch_y0, batch_t, batch_y = DataLoader.get_batch(data_train, time_train)

            batch_y0, batch_t, batch_y = DataLoader.get_batch(data_train, time_train, batch_size=batch_size, batch_time=batch_time,)

            pred_y = self.model(batch_y0, batch_t, RK4Solver, training=False)
            loss = torch.mean(torch.square(pred_y - batch_y))
            loss.backward()
            # Gradient clipping 추가
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            loss_history.append(loss.item())
            
            if iter % 10 == 0:
                with torch.no_grad():
                    pred_y_train = self.model(data_train[0], time_train, RK4Solver, training=False)
                    pred_y_valid = self.model(data_valid[0], time_valid, RK4Solver, training=False)
                    train_loss = torch.mean(torch.abs(pred_y_train - data_train))
                    valid_loss = torch.mean(torch.abs(pred_y_valid - data_valid))
                    
                    print(f'Iter {iter:04d} | Train Loss {train_loss:.6f}, Valid Loss {valid_loss:.6f}')
                    
                    if valid_loss < best_valid_loss:
                        best_valid_loss = valid_loss
                        torch.save(self.model.state_dict(), self.save_path)
        return loss_history









def Train_NeuralODE(_Input, _Output, _Time, config, paths):
    start_time = time.time()

    dynamic_indices = config['dynamic_index_to_use']

    (
        time_train,
        time_test,
        time_valid,
        data_train,
        data_test,
        data_valid,
    ) = DataLoader.load_data(
        paths['data'],
        dynamic_indices,
        config['uniform'],
    )

    input_dim = len(dynamic_indices)

    node = NeuralODE(
        ODEFunc(
            input_dim,
            hidden_dim=config['hidden_dim'],
        )
    )

    best_model_path = (
        Path(paths['model']) / 'NeuralODE.pt'
    )

    optimizer = optim.Adam(
        node.parameters(),
        lr=config['lr'],
        weight_decay=config['weight_decay'],
    )

    trainer = Trainer(
        node,
        optimizer,
        best_model_path,
    )

    loss_history = []

    if config['training_mode']:
        loss_history = trainer.train(
            data_train,
            time_train,
            data_valid,
            time_valid,
            num_epochs=config['num_epochs'],
            batch_size=config['batch_size'],
            batch_time=config['batch_time'],
        )

    train_time = time.time() - start_time

    node.load_state_dict(
        torch.load(best_model_path)
    )

    infer_start = time.time()

    with torch.no_grad():
        pred_y_test = node(
            data_test[0],
            time_test,
            RK4Solver,
            training=False,
        )

    infer_time = time.time() - infer_start

    indices = {
        '': [2, 5],
        '_velocity': [1, 4],
        '_displacement': [0, 3],
    }

    for suffix, output_indices in indices.items():
        Pred = np.array(
            pred_y_test[:, output_indices]
        )
        x = np.array(time_test)
        y = np.array(
            data_test[:, output_indices]
        )

        joblib.dump(
            {
                'pred': Pred,
                'input': x,
                'output': y,
                'time': x,
                'config': config,
                'train_loss': np.array(loss_history),
                'valid_loss': '',
                'train_time': train_time,
                'infer_time': infer_time,
            },
            Path(paths['pred'])
            / f'NeuralODE{suffix}.joblib',
        )

    return loss_history, [], node