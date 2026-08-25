# Long-Term Extrapolation of Data-Driven Models for Multibody Dynamics: A Unified Evaluation Framework and Comparative Investigation

### Authors

Hee-Sun Choi<sup>1</sup>, Min-Jae Jung<sup>2</sup>, Seok-Hee Han<sup>2</sup>, Hyeonseok Yang<sup>2</sup>, Seongji Han<sup>3,&#42;</sup>, Jin-Gyun Kim<sup>2,&#42;</sup>

<sup>&#42;</sup> Corresponding authors.

### Affiliations

<sup>1</sup> Department of Artificial Intelligence and Robotics, Sejong University, 209 Neungdong-ro, Gwangjin-gu, Seoul 05006, Republic of Korea

<sup>2</sup> Department of Mechanical Engineering (Integrated Engineering), Kyung Hee University, 1732 Deogyeong-daero, Giheung-gu, Yongin-si, Gyeonggi-do 17104, Republic of Korea

<sup>3</sup> Department of Mechatronics Engineering, Chungnam National University, 99 Daehak-ro, Yuseong-gu, Daejeon 34134, Republic of Korea

---

This repository provides the supporting code, datasets, and RecurDyn model for the paper above. Five data-driven modeling methods are trained on three multibody dynamics benchmarks through a single shared pipeline, using identical splits, identical preprocessing, and identical output format, so that their long-term behavior can be compared on equal footing. The test split extends beyond the training time window, and that extrapolation region is what the study measures.

## Benchmarks

| Example | Description | Variants |
|---|---|---|
| `single_pendulum` | Damped single pendulum (`c = 0.3`) | `clean`, `noise10%` … `noise40%` |
| `double_pendulum` | Double pendulum, clean data | `weak`, `moderate`, `strong` chaoticity |
| `VT` | Transmission vibration system, 3-DOF acceleration response | `clean` |

## Methods

`MLP`, `LSTM`, `PINN` (DeepXDE), `SINDy` (SINDy-PI), and `NeuralODE` (explicit RK4, one variant per benchmark). See [methods/](methods/). PINN is not applied to `VT`.

## Requirements

```
python >= 3.9
numpy  scipy  matplotlib  scikit-learn  tqdm  joblib  torch
pysindy    # only for Method = 'SINDy'
deepxde    # only for Method = 'PINN'
```

`pysindy` and `deepxde` are imported lazily, so they are not needed unless those methods are selected.

## Usage

Pick the benchmark and method by changing the two index selectors near the bottom of [run.py](run.py):

```python
Example = { 0: 'single_pendulum_clean', ..., 8: 'VT_clean' }[0]   # <- change this index
Method  = { 0: 'MLP', 1: 'LSTM', 2: 'PINN', 3: 'SINDy', 4: 'NeuralODE' }[0]
```

Then run from the repository root (all paths are relative to it):

```bash
python run.py
```

Seeds are fixed for reproducibility. If a dataset's `.txt` files are missing, the matching generator in [data/data_creation/](data/data_creation/) regenerates them automatically.

## Outputs

Written to directories mirroring the `data/` layout:

```
model/<example>/<variant>/<Method>.pt        trained weights (best validation loss)
pred/<example>/<variant>/<Method>.joblib     predictions, losses, timings, config
fig/<example>/<variant>/                     figures
```

The `.joblib` bundle contains `pred`, `input`, `output`, `time`, `config`, `train_loss`, `valid_loss`, `train_time`, and `infer_time`, which is enough to redraw any figure without retraining.

## Layout

```
run.py              entry point: pick example + method, train, save
config.py           physical parameters and hyperparameters per (example, method)
data_loader.py      dataset loading, splitting, per-method preprocessing
methods/            trainers, dispatched by get_trainer()
data/               benchmark datasets + generators in data_creation/
```

## Data notes

- Pendulum data is generated from the governing ODEs and fully reproducible; noise is additive Gaussian, scaled as a percentage of peak amplitude.
- `VT` data comes from a multibody simulation of [Vibrating_transmission.rdyn](data/data_creation/Vibrating_transmission.rdyn), a RecurDyn 2025 model. The raw `VT_Dense_PointA_{Pos,Vel,Acc}.csv` exports are included; `scaler*.pkl` stores the z-score parameters for mapping predictions back to physical units.
- `*_widertimerange` VT splits cover a longer extrapolation horizon.
