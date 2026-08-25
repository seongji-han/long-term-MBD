import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple, List, Optional
import logging
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import pickle, copy, joblib



class RK4Solver:
    @staticmethod
    def solve(func: nn.Module, t: float, dt: float, y: torch.Tensor) -> torch.Tensor:
        """Runge-Kutta 4차 방법으로 ODE를 풉니다."""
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
    def __init__(self, hidden_dim: int = 256):  # hidden_dim를 128로 증가
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 6)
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
    def load_data(data_path: str, config: dict) -> Tuple[torch.Tensor, ...]:
        data_path = Path(data_path)

        # config['data_acc_ind'] contains the acceleration indices in the
        # original nine-column VT data. Neural ODE is trained on each
        # acceleration and its preceding velocity.
        state_indices = [
            index
            for acc_index in config['data_acc_ind']
            for index in (acc_index - 1, acc_index)
        ]

        def load_and_process(prefix: str) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
            time = np.loadtxt(
                data_path / f'input_{prefix}.txt',
                skiprows=1,
            )
            data = np.loadtxt(
                data_path / f'output_{prefix}.txt',
                skiprows=1,
            )
            time_orig = copy.deepcopy(time)
            if config['time_scaled']:
                time = time * config['time_scale_factor']

            time = torch.tensor(time.reshape(-1, 1), dtype=torch.float32)
            data = torch.tensor(data, dtype=torch.float32)
            
            combined = torch.cat((time, data), dim=1)
            sorted_data = combined[combined[:, 0].argsort()]
            combined_state_indices = [index + 1 for index in state_indices]
            return sorted_data[:, 0], sorted_data[:, combined_state_indices], time_orig

        time_train, data_train, time_orig_train = load_and_process("train")
        time_test, data_test, time_orig_test = load_and_process("test")
        time_valid, data_valid, time_orig_valid = load_and_process("valid")

        return time_train, time_test, time_valid, data_train, data_test, data_valid, time_orig_train, time_orig_test, time_orig_valid

    @staticmethod
    def get_batch(data: torch.Tensor, time: torch.Tensor, batch_size: int = 128, batch_time: int = 20) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
              n_iterations: int, batch_size: int, batch_time: int) -> List[float]:
        best_valid_loss = float('inf')
        loss_history = []
        
        for iter in tqdm(range(n_iterations + 1)):
            self.optimizer.zero_grad()
            batch_y0, batch_t, batch_y = DataLoader.get_batch(
                data_train,
                time_train,
                batch_size=batch_size,
                batch_time=batch_time,
            )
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
    noise_level_str = config['noise_level']
    time_suffix = '_timescaled' if config['time_scaled'] else ''

    time_train, time_test, time_valid, data_train, data_test, data_valid, time_orig_train, time_orig_test, time_orig_valid = DataLoader.load_data(
        paths['data'],
        config,
    )
    
    node = NeuralODE(ODEFunc(hidden_dim=config['hidden_dim']))
    best_model_path = Path(paths['model']) / f"MBD_VT_model_vel_acc_{noise_level_str}.pth"
    optimizer = optim.Adam(node.parameters(), lr=config['lr'])
    trainer = Trainer(node, optimizer, best_model_path)
    
    loss_history = trainer.train(
        data_train,
        time_train,
        data_valid,
        time_valid,
        n_iterations=config['n_iterations'],
        batch_size=config['batch_size'],
        batch_time=config['batch_time'],
    )

    node.load_state_dict(torch.load(best_model_path))
    with torch.no_grad():
        pred_y_test = node(data_test[0].unsqueeze(0), time_test, RK4Solver, training=False)
        pred_y_test = pred_y_test.squeeze(1)
        print("Prediction shape (normalized):", pred_y_test.shape)
    
    scaler_path = Path(paths['data']) / f'scaler.pkl'
    scaler_dict = joblib.load(scaler_path)
    scaler_vel = scaler_dict['Vel']  # 예: {'method': 'z-score', 'mean': ..., 'std': ...}
    scaler_acc = scaler_dict['Acc']
    
    pred_vel = pred_y_test[:, [0, 2, 4]]
    pred_acc = pred_y_test[:, [1, 3, 5]]
    
    std_vel = torch.tensor(scaler_vel['std'], dtype=pred_y_test.dtype, device=pred_y_test.device)
    mean_vel = torch.tensor(scaler_vel['mean'], dtype=pred_y_test.dtype, device=pred_y_test.device)
    std_acc = torch.tensor(scaler_acc['std'], dtype=pred_y_test.dtype, device=pred_y_test.device)
    mean_acc = torch.tensor(scaler_acc['mean'], dtype=pred_y_test.dtype, device=pred_y_test.device)
    
    pred_vel_orig = pred_vel * std_vel + mean_vel
    pred_acc_orig = pred_acc * std_acc + mean_acc

    prediction_path = Path(paths['pred']) / f'NeuralODE{time_suffix}.pkl'
    joblib.dump(
        {'pred': pred_acc_orig, 'time': time_orig_test},
        prediction_path,
    )

    pred_y_restored = pred_y_test.clone()
    pred_y_restored[:, 0] = pred_vel_orig[:, 0]
    pred_y_restored[:, 1] = pred_acc_orig[:, 0]
    pred_y_restored[:, 2] = pred_vel_orig[:, 1]
    pred_y_restored[:, 3] = pred_acc_orig[:, 1]
    pred_y_restored[:, 4] = pred_vel_orig[:, 2]
    pred_y_restored[:, 5] = pred_acc_orig[:, 2]

    true_vel = data_test[:, [0, 2, 4]]
    true_acc = data_test[:, [1, 3, 5]]
    
    std_vel_true = torch.tensor(scaler_vel['std'], dtype=data_test.dtype, device=data_test.device)
    mean_vel_true = torch.tensor(scaler_vel['mean'], dtype=data_test.dtype, device=data_test.device)
    std_acc_true = torch.tensor(scaler_acc['std'], dtype=data_test.dtype, device=data_test.device)
    mean_acc_true = torch.tensor(scaler_acc['mean'], dtype=data_test.dtype, device=data_test.device)
    
    true_vel_orig = true_vel * std_vel_true + mean_vel_true
    true_acc_orig = true_acc * std_acc_true + mean_acc_true
    
    true_data_restored = data_test.clone()
    true_data_restored[:, 0] = true_vel_orig[:, 0]
    true_data_restored[:, 1] = true_acc_orig[:, 0]
    true_data_restored[:, 2] = true_vel_orig[:, 1]
    true_data_restored[:, 3] = true_acc_orig[:, 1]
    true_data_restored[:, 4] = true_vel_orig[:, 2]
    true_data_restored[:, 5] = true_acc_orig[:, 2]
    
    mse = torch.mean((true_data_restored - pred_y_restored) ** 2)
    rmse = torch.sqrt(mse)
    mean_abs_true = torch.mean(torch.abs(true_data_restored))
    mape = (rmse / mean_abs_true) * 100
    print(f"Relative error (RMSE as percentage): {mape.item():.2f}%")

    correlations = []
    for i in range(true_data_restored.shape[1]):
        true_i = true_data_restored[:, i]
        pred_i = pred_y_restored[:, i]
        cov = torch.mean((true_i - torch.mean(true_i)) * (pred_i - torch.mean(pred_i)))
        corr = cov / (torch.std(true_i) * torch.std(pred_i) + 1e-8)
        correlations.append(corr.item())

    print("Correlation coefficients for each variable:")
    for i, corr in enumerate(correlations):
        print(f"  Variable {i+1}: {corr:.4f}")

    avg_corr = sum(correlations) / len(correlations)
    print(f"Average correlation coefficient: {avg_corr:.4f}")
    
    return loss_history, [], node
