# Long-Term Extrapolation of Data-Driven Models for Multibody Dynamics: A Unified Evaluation Framework and Comparative Investigation

### Authors

Hee-Sun Choi<sup>1</sup>, Min-Jae Jung<sup>2</sup>, Seok-Hee Han<sup>2</sup>, Hyeonseok Yang<sup>2</sup>, Seongji Han<sup>3,&#42;</sup>, Jin-Gyun Kim<sup>2,&#42;</sup>

<sup>&#42;</sup> Corresponding authors.

### Affiliations

<sup>1</sup> Department of Artificial Intelligence and Robotics, Sejong University, 209 Neungdong-ro, Gwangjin-gu, Seoul 05006, Republic of Korea

<sup>2</sup> Department of Mechanical Engineering (Integrated Engineering), Kyung Hee University, 1732 Deogyeong-daero, Giheung-gu, Yongin-si, Gyeonggi-do 17104, Republic of Korea

<sup>3</sup> Department of Mechatronics Engineering, Chungnam National University, 99 Daehak-ro, Yuseong-gu, Daejeon 34134, Republic of Korea

---

This repository provides the supporting code, datasets, and RecurDyn model for the paper above. Five data-driven modeling methods are compared on the original pendulum and transmission benchmarks, and on an added nonlinear mass–spring family with 2, 4, and 6 degrees of freedom. The test interval extends beyond the training window.

## Benchmarks

| Example | Description | Variants |
|---|---|---|
| `single_pendulum` | Damped single pendulum (`c = 0.3`) | `clean`, `noise10%` … `noise40%` |
| `double_pendulum` | Double pendulum, clean data | `weak`, `moderate`, `strong` |
| `VT` | Transmission vibration system, 3-DOF acceleration response | `clean` |
| mass–spring family | Nonlinear chain with the same coefficients and local coupling | 2, 4, and 6 DOF |

The mass–spring comparison is in [experiments/mass_spring_family/](experiments/mass_spring_family/). Its settings are in `protocol.json`.

## Methods

`MLP`, `LSTM`, `PINN` (DeepXDE), `SINDy` (SINDy-PI), and `NeuralODE` (explicit RK4). See [methods/](methods/). PINN is not applied to `VT`.

On the original benchmarks, LSTM predicts the next acceleration from the previous 20 observed accelerations, and SINDy-PI uses measured states with a past-only derivative estimate. MLP maps time to acceleration. Neural ODE integrates from the initial state.

For the mass–spring family, training covers 0–5 s at 0.005 s. Midpoint validation stays inside that interval. The reported acceleration NRMSE uses the 3,000 samples with t > 5 s through 20 s. Neural results are the mean and sample standard deviation over seeds 42, 123, and 2026. SINDy-PI is a single deterministic fit. MLP reads time and returns acceleration. LSTM uses the previous 20 measured accelerations at every step. PINN evaluates a displacement network trained on the equation residual and differentiates it for acceleration. Neural ODE integrates the initial state [q, v, a] without later observations. SINDy-PI evaluates learned local spring and damping terms from the previous measured positions and velocities, without an online derivative feature. LSTM uses the same 13 completed candidates at each DOF; the selected settings are 2×64 with learning rate 0.005 for 2 and 6 DOF, and 2×32 with learning rate 0.001 for 4 DOF. MLP, PINN, and Neural ODE use 16, 8, and 8 candidates. Selection keeps the smallest network within 1% of the best validation score. A broader 80-candidate LSTM search was stopped before completion.

## Requirements

Python 3.12. Install the pinned packages in [requirements.txt](requirements.txt):

```
numpy  scipy  matplotlib  scikit-learn  tqdm  joblib  torch  torchdiffeq
pysindy    # Method = 'SINDy'
deepxde    # Method = 'PINN'
PyWavelets # transmission wavelet figures
```

## Usage

From the repository root:

```bash
python run.py --task check
python run.py --task train --example single_pendulum_clean --method MLP
python run.py --task metrics
```

`--task` accepts `check`, `train`, `figures`, `metrics`, `learning-history`, `timings`, `lstm-autonomous`, `sindy-autonomous`, `sindy-refit`, and `lyapunov`. The default is `check`, which only loads the original datasets. `--example` is one of the nine original cases, from `single_pendulum_clean` through `VT_clean`.

Saved training outputs are written under `results/` and are not included in this repository.

The mass–spring entry point is `experiments/mass_spring_family/run.py`, with tasks `verify`, `replay`, and `summary`. Those tasks read saved predictions and checkpoints under `results/`, which are not in this repository. The manuscript figures can be redrawn from the included plot inputs:

```bash
python experiments/mass_spring_family/evaluation/plot_v2_family.py --output-dir figures
```

## Layout

```
run.py              original benchmarks: check, train, figures, and diagnostics
config.py           physical parameters and hyperparameters per (example, method)
data_loader.py      dataset loading, splitting, per-method preprocessing
methods/            trainers, dispatched by get_trainer()
evaluation/         figure, metric, timing, and learning-history scripts
experiments/        autonomous checks, SINDy refit, Lyapunov, and the mass–spring family
data/               benchmark datasets and generators in data_creation/
```

## Data notes

- Pendulum data is generated from the governing ODEs. Noise is additive Gaussian, scaled as a percentage of peak amplitude.
- `VT` data comes from a multibody simulation of [Vibrating_transmission.rdyn](data/data_creation/Vibrating_transmission.rdyn), a RecurDyn 2025 model. The raw `VT_Dense_PointA_{Pos,Vel,Acc}.csv` exports are included.
- Mass–spring reference metadata is under `experiments/mass_spring_family/data/`.
