import os
import time

import joblib
import numpy as np
import torch
import torch.nn as nn



class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=2):
        super(LSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        output = self.fc(lstm_out[:, -1, :])
        return output



def Train_LSTM(Input, Output, Time, config, paths):
    start_time = time.time()

    input_size, hidden_size, output_size, num_layers, lr, batch_size, num_epochs = config['input_size'], config['hidden_size'], config['output_size'], config['num_layers'], config['lr'], config['batch_size'], config['num_epochs']


    for k in ['train', 'valid', 'test']:
        Input[k] = torch.FloatTensor(Input[k])
        Output[k] = torch.FloatTensor(Output[k])

    X_train_tensor = Input['train']
    y_train_tensor = Output['train'][:,1:] ## exclude time 
    X_valid_tensor = Input['valid']
    y_valid_tensor = Output['valid'][:,1:] ## exclude time 

    model = LSTM(input_size=input_size, hidden_size=hidden_size, output_size=output_size, num_layers=num_layers)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=20)
    prev_lr = scheduler.get_last_lr()[0]
    
    train_losses, valid_losses = [], []
    num_batches = int(np.ceil(len(X_train_tensor) / batch_size))
    best_valid_loss = float('inf')

    best_model_name = paths['model']+config['method']+'.pt'
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for i in range(0, len(X_train_tensor), batch_size):
            X_batch = X_train_tensor[i:i+batch_size]
            y_batch = y_train_tensor[i:i+batch_size]
            
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_train_loss = total_loss / num_batches
        train_losses.append(avg_train_loss)
        
        model.eval()
        with torch.no_grad():
            y_valid_pred = model(X_valid_tensor)
            valid_loss = criterion(y_valid_pred, y_valid_tensor)
        valid_losses.append(valid_loss.item())
        
        scheduler.step(valid_loss)
        current_lr = scheduler.get_last_lr()[0]
    
        if valid_loss.item() < best_valid_loss:
            best_valid_loss = valid_loss.item()
            torch.save(model.state_dict(), best_model_name)
        
        if current_lr != prev_lr:
            print(f"Epoch {epoch+1}: Learning Rate changed to {current_lr:.6f}")
            prev_lr = current_lr
       
        if (epoch+1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}, Validation Loss: {valid_loss.item():.4f}')

    end_time = time.time()

    model.load_state_dict(torch.load(best_model_name))
    x, y = Input['test'], Output['test']
    T = y[:,0].numpy()
    Label = y[:,1:]

    infer_time = time.time()
    Pred = model(x).detach().cpu().numpy()
    infer_time = time.time() - infer_time

    if os.path.exists(paths['data'] + 'scaler.pkl'): 
        scaler_dict = joblib.load(paths['data'] + 'scaler.pkl')
        scaler = scaler_dict['Acc']
        Label = Label*(scaler['std'] + 1e-8) + scaler['mean']
        Pred = Pred*(scaler['std'] + 1e-8) + scaler['mean']

    joblib.dump({'pred':Pred, 'input':x, 'output':Label, 'time':T, 'config':config, 'train_loss':train_losses, 'valid_loss':valid_losses, 'train_time':(end_time-start_time), 'infer_time':infer_time}, paths['pred'] + config['method'] + '.joblib')

    return train_losses, valid_losses, model