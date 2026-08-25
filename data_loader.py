import copy
import os
import subprocess
from pathlib import Path
import numpy as np
import torch


get_sol_str = lambda config, ind: [config['str_dynamics_all'][i] for i in ind]



class DataLoader_custom:
    def __init__(self, base_path: str):
        self.base_path = Path(base_path)

    def load_data(self, paths, config):
        datasets = {}
        for split in ['train', 'test', 'valid']:
            filename = paths['data'] + 'input_%s.txt' % split

            if not os.path.exists(filename):
                file_createdata = paths['data_creation'] + "create_data_%s.py" % config['example']
                subprocess.run(["python", file_createdata])

            input_data = np.loadtxt(filename, delimiter='\t', skiprows=1)
            output_data = np.loadtxt(filename.replace('input', 'output'), delimiter='\t', skiprows=1)
            assert(np.all(np.diff(input_data) > 0.)) ## time is in the increasing order. 
        
            datasets['time_' + split] = input_data.reshape(-1, 1)
            datasets['data_' + split] = output_data

        Time = {'train':datasets["time_train"], 'test':datasets["time_test"], 'valid':datasets["time_valid"]}
        Dynamics = {'train':datasets["data_train"], 'test':datasets["data_test"], 'valid':datasets["data_valid"]}
        
        return {'time':Time, 'dynamics':Dynamics}

    @staticmethod
    def get_batch(data, time, batch_size=32, batch_time=20): ##data = dynamics data
        data_length = data.shape[0] - batch_time
        start_indices = np.random.choice(data_length, batch_size, replace=False)

        batch_y0 = data[start_indices]
        batch_t = time[:batch_time]
        batch_y = torch.stack([data[idx:idx+batch_time] for idx in start_indices], dim=1)

        return batch_y0, batch_t, batch_y

    def preprocess_data(self, datasets, config):
        Time, Dynamics = copy.deepcopy(datasets['time']), copy.deepcopy(datasets['dynamics'])
        datatype = ['train', 'valid', 'test']

        Input, Output = {},{}

        J = np.array(config['data_acc_ind'])

        if config['method'] in ['MLP', 'PINN', 'NeuralODE', 'NeuralODEextended']:

            for k in datatype:
                Dynamics[k] = Dynamics[k][:, list(J)] ## take the acceleration only (2:alpha1, 6:alpha6)
            Input = Time 
            Output = Dynamics
            assert(Input['train'].shape[0] == Output['train'].shape[0])

        elif config['method'] == 'SINDy'  :


            ind_U = list(J-2) + list(J-1) ##[0,3,1,4] for double pendulum
            ind_dotU = list(J-1) + list(J) ##[1,4,2,5]
            print('ind_U solutions: ', get_sol_str(config, ind_U))
            print('ind_dot{U} solutions: ', get_sol_str(config, ind_dotU))

            X, dX, T = {},{},{}
            for k in ['train', 'test']:
                T[k] = Time[k].reshape(-1)
                X[k] = Dynamics[k][:, ind_U] #X = [u, v, dot{u}, dot{v}]
                dX[k] = Dynamics[k][:, ind_dotU] #dX = [dot{u}, dot{v}, ddot{u}, ddot{u}]
            

            Input = X 
            Output = dX
            Time = T
            for k in ['train', 'test']: assert(np.max(abs(np.diff(Time[k]) - np.diff(Time[k])[0])) < 5e-15) ## SINDy needs uniformly distributed temporal data


        elif config['method'] == 'LSTM':
            for k in datatype: 
                combined = np.concatenate((Time[k].reshape(-1, 1), Dynamics[k]), axis=1)
                sorted_data = combined[np.argsort(combined[:, 0])]
                Time[k] = sorted_data[:, 0].reshape(-1,1)
                Dynamics[k] = sorted_data[:, list(J+1)] ## take the acceleration only
                assert(Time[k].shape[0] == Dynamics[k].shape[0])

            seq_len = config['seq_len']

            for k in datatype:
                v = np.hstack([Time[k], Dynamics[k]])
                Output[k] = np.array([v[i+seq_len] for i in range(len(v) - seq_len)])

                v = v[:,1:] ## exclude Time
                Input[k] = np.array([v[i:i+seq_len] for i in range(len(v) - seq_len)])

        else:
            raise ValueError('No data is loaded for this method')

        return Input, Output, Time
