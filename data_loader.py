import copy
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
            data_path = Path(paths['data'])
            input_path = data_path / f'input_{split}.txt'
            output_path = data_path / f'output_{split}.txt'
            input_data = np.loadtxt(input_path, delimiter='\t', skiprows=1)
            output_data = np.loadtxt(output_path, delimiter='\t', skiprows=1)
            if not np.all(np.diff(input_data.reshape(-1)) > 0.):
                raise ValueError(f'Time is not strictly increasing: {input_path}')
            if input_data.size != output_data.shape[0]:
                raise ValueError(f'Input/output length mismatch: {data_path}')
            if not np.isfinite(input_data).all() or not np.isfinite(output_data).all():
                raise ValueError(f'Non-finite input/output data: {data_path}')

            datasets['time_' + split] = input_data.reshape(-1, 1)
            datasets['data_' + split] = output_data

        Time = {'train':datasets["time_train"], 'test':datasets["time_test"], 'valid':datasets["time_valid"]}
        Dynamics = {'train':datasets["data_train"], 'test':datasets["data_test"], 'valid':datasets["data_valid"]}

        return {'time':Time, 'dynamics':Dynamics}

    @staticmethod
    def get_batch(data, time, batch_size=32, batch_time=20):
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
                Dynamics[k] = Dynamics[k][:, list(J)]
            Input = Time
            Output = Dynamics
            assert(Input['train'].shape[0] == Output['train'].shape[0])

        elif config['method'] == 'SINDy'  :


            ind_U = list(J-2) + list(J-1)
            ind_dotU = list(J-1) + list(J)
            print('ind_U solutions: ', get_sol_str(config, ind_U))
            print('ind_dot{U} solutions: ', get_sol_str(config, ind_dotU))

            X, dX, T = {},{},{}
            for k in ['train', 'test']:
                T[k] = Time[k].reshape(-1)
                X[k] = Dynamics[k][:, ind_U]
                dX[k] = Dynamics[k][:, ind_dotU]


            Input = X
            Output = dX
            Time = T
            for k in ['train', 'test']: assert(np.max(abs(np.diff(Time[k]) - np.diff(Time[k])[0])) < 5e-15)


        elif config['method'] == 'LSTM':
            for k in datatype:
                combined = np.concatenate((Time[k].reshape(-1, 1), Dynamics[k]), axis=1)
                sorted_data = combined[np.argsort(combined[:, 0])]
                Time[k] = sorted_data[:, 0].reshape(-1,1)
                Dynamics[k] = sorted_data[:, list(J+1)]
                assert(Time[k].shape[0] == Dynamics[k].shape[0])

            seq_len = config['seq_len']

            for k in datatype:
                v = np.hstack([Time[k], Dynamics[k]])
                Output[k] = np.array([v[i+seq_len] for i in range(len(v) - seq_len)])

                v = v[:,1:]
                Input[k] = np.array([v[i:i+seq_len] for i in range(len(v) - seq_len)])

        else:
            raise ValueError('No data is loaded for this method')

        return Input, Output, Time
