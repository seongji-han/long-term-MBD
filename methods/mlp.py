
import os
import time

import joblib
import torch
import torch.nn as nn


class MLP(nn.Module):
    """개선된 MLP 모델"""
    def __init__(self, input_size, hidden_sizes, output_size, dropout_rate=0.1):
        super(MLP, self).__init__()
    
        layers = []
        prev_size = input_size
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                # nn.ReLU(),
                nn.ELU(),
                nn.BatchNorm1d(hidden_size),
                nn.Dropout(dropout_rate)
            ])
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)




def Train_MLP(Input, Output, Time, config, paths):
    start_time = time.time()

    input_size, hidden_size, output_size, lr, num_epochs = config['input_size'], config['hidden_size'], config['output_size'], config['lr'], config['num_epochs']

    for k in ['train', 'valid']:
        Input[k] = torch.FloatTensor(Input[k])
        Output[k] = torch.FloatTensor(Output[k])

    model = MLP(config['input_size'], config['hidden_size'], config['output_size'], dropout_rate=0.1)

    X_train = Input['train']
    y_train = Output['train']
    X_valid = Input['valid']
    y_valid = Output['valid']

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=20)
    prev_lr = scheduler.get_last_lr()[0]

    train_losses, valid_losses = [], []
    best_valid_loss = float('inf')
    best_model_name = paths['model']+config['method']+'.pt'

    for epoch in range(config['num_epochs']):

        optimizer.zero_grad()
        y_pred = model(X_train)
        train_loss = criterion(y_pred, y_train)
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            y_valid_pred = model(X_valid)
            valid_loss = criterion(y_valid_pred, y_valid)

        train_losses.append(train_loss.item())
        valid_losses.append(valid_loss.item())

        ### Learning rate 조정
        scheduler.step(valid_loss)
        current_lr = scheduler.get_last_lr()[0]

        ### Early stopping
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            torch.save(model.state_dict(), best_model_name)

        if current_lr != prev_lr:
            print(f"Epoch {epoch+1}: Learning Rate changed to {current_lr:.6f}")
            prev_lr = current_lr

        if (epoch + 1) % 100 == 0:
            print(f'Epoch [{epoch + 1}/{config["num_epochs"]}], '
                        f'Train Loss: {train_loss:.6f}, Validation Loss: {valid_loss:.6f}')

    end_time = time.time()
    ####################################################################
    ### Load the best model and save the predictions for test dataset
    ###################################################################
    model.load_state_dict(torch.load(best_model_name))
    x, y = Input['test'], Output['test']

    infer_time = time.time()
    Pred = model(torch.FloatTensor(x)).data.cpu().numpy()
    infer_time = time.time() - infer_time

    if os.path.exists(paths['data'] + 'scaler.pkl'): 
        scaler_dict = joblib.load(paths['data'] + 'scaler.pkl')
        scaler = scaler_dict['Acc']
        y = y*(scaler['std'] + 1e-8) + scaler['mean']
        Pred = Pred*(scaler['std'] + 1e-8) + scaler['mean']

    joblib.dump({'pred':Pred, 'input':x, 'output':y, 'time':Time, 'config':config, 'train_loss':train_losses, 'valid_loss':valid_losses, 'train_time':(end_time-start_time), 'infer_time':infer_time}, paths['pred'] + config['method'] + '.joblib')

    return train_losses, valid_losses, model

