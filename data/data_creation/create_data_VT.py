import numpy as np
import matplotlib.pyplot as plt
import os, joblib

import numpy as np
import matplotlib.pyplot as plt
import os
import pickle
from pathlib import Path

def add_noise(data, noise_level=0.0, seed=42):


    if noise_level <= 0:
        return data.copy()

    np.random.seed(seed)
    noisy_data = np.empty_like(data)
    for i in range(data.shape[1]):
        max_amp = np.max(np.abs(data[:, i]))
        noise = np.random.normal(0, noise_level * max_amp, size=data[:, i].shape)
        noisy_data[:, i] = data[:, i] + noise
    return noisy_data


def normalize_data(data, method="z-score", return_scaler=False):

    if method == "z-score":
        mean = np.mean(data, axis=0)
        std = np.std(data, axis=0)
        normalized_data = (data - mean) / (std + 1e-8)
        scaler = {'method': 'z-score', 'mean': mean, 'std': std}
    elif method == "min-max":
        min_val = np.min(data, axis=0)
        max_val = np.max(data, axis=0)
        normalized_data = (data - min_val) / (max_val - min_val + 1e-8)
        scaler = {'method': 'min-max', 'min': min_val, 'max': max_val}
    else:
        raise ValueError("method는 'z-score' 또는 'min-max' 중 하나여야 합니다.")

    if return_scaler:
        return normalized_data, scaler
    else:
        return normalized_data


def main():
    for timerange in ['normal', 'wider']:
        for want_normalize in [True, False]:
            for noise_level in [0.0, 0.1]:

                scalers = {}


                Time = {k: {} for k in ['train', 'valid', 'test']}
                Dynamics = {k: {} for k in ['train', 'valid', 'test']}

                for dynamics_name in ['Pos', 'Vel', 'Acc']:

                    FolderData = str(Path(__file__).resolve().parents[1] / 'VT') + os.sep

                    file_path = FolderData + "VT_Dense_PointA_%s.csv" % dynamics_name
                    data = np.genfromtxt(file_path, delimiter=",", skip_header=1)


                    time_all = data[:, 1]
                    dynamics = data[:, 2:5]
                    n_total = data.shape[0]


                    scaler_method = 'z-score'

                    if want_normalize == True:
                        dynamics, scaler = normalize_data(dynamics, method=scaler_method, return_scaler=True)
                    else:
                        scaler = ''


                    scalers[dynamics_name] = scaler


                    timestep = 5
                    train_size = 2500
                    valid_size = 250
                    test_size  = 4999


                    if timerange == 'normal':
                        train_indices = np.array(range(0, train_size))
                    elif timerange == 'wider':
                        train_indices = np.array(range(0, int(len(time_all)/2) ))
                        train_indices = train_indices[::int(len(train_indices)/train_size)]

                    valid_indices = train_indices[::2]

                    test_indices = np.array(range(0,len(time_all)))


                    J = dynamics_name
                    Time['train'][J] = time_all[train_indices]
                    Dynamics['train'][J] = dynamics[train_indices]

                    Time['valid'][J] = time_all[valid_indices]
                    Dynamics['valid'][J] = dynamics[valid_indices]

                    Time['test'][J] = time_all[test_indices]
                    Dynamics['test'][J] = dynamics[test_indices]


                    intersect_train_val = np.intersect1d(train_indices, valid_indices)
                    intersect_train_test = np.intersect1d(train_indices, test_indices)
                    intersect_val_test = np.intersect1d(valid_indices, test_indices)

                    print(f"[{dynamics_name}] Intersection between training and validation indices:", intersect_train_val)
                    print(f"[{dynamics_name}] Intersection between training and test indices:", intersect_train_test)
                    print(f"[{dynamics_name}] Intersection between validation and test indices:", intersect_val_test)

                    if (intersect_train_val.size == 0 and
                        intersect_train_test.size == 0 and
                        intersect_val_test.size == 0):
                        print(f"[{dynamics_name}] No overlapping indices among training, validation, and test datasets.")
                    else:
                        print(f"[{dynamics_name}] There is overlap in the datasets.")


                    if noise_level > 0.:

                        for k in ['train', 'valid']:
                            Dynamics[k][J] = add_noise(Dynamics[k][J], noise_level=noise_level, seed=42)


                noise_str = {0.0: "clean", 0.1: "noise10%"}[noise_level]
                scaler_save_dir = str(Path(FolderData) / noise_str) + os.sep
                os.makedirs(scaler_save_dir, exist_ok=True)

                etc = {True:'', False:'_notnormalized'}[want_normalize]
                etc_2 = {'normal':'', 'wider':'_widertimerange'}[timerange]
                scaler_save_path = scaler_save_dir + "scaler%s%s.pkl" % (etc, etc_2)
                print(scalers)

                joblib.dump(scalers, scaler_save_path)


                print(f"Scalers saved to: {scaler_save_path}")


                folder = FolderData + '%s/' % ({0.0: 'clean', 0.1: 'noise10%'}[noise_level])
                os.makedirs(folder, exist_ok=True)

                for k in ['train', 'valid', 'test']:

                    np.savetxt(folder + 'input_%s%s%s.txt' % (k, etc, etc_2), Time[k]['Acc'].reshape(-1, 1), delimiter='\t', header="Time", comments="")

                    dynamics_all = np.hstack([Dynamics[k][j] for j in ['Pos', 'Vel', 'Acc']])

                    dynamics_all = np.hstack([dynamics_all[:, j].reshape(-1, 1) for j in [0, 3, 6, 1, 4, 7, 2, 5, 8]])
                    assert(dynamics_all.shape[1] == 9)
                    np.savetxt(folder + 'output_%s%s%s.txt' % (k,etc, etc_2), dynamics_all, delimiter='\t',
                               header="Pos_TX\tVel_TX\tAcc_TX\tPos_TY\tVel_TY\tAcc_TY\tPos_TZ\tVel_TZ\tAcc_TZ", comments="")


if __name__ == "__main__":
    main()
