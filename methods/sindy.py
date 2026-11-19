import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import r2_score

from importlib.metadata import version

REQUIRED_PYSINDY_VERSION = '1.7.2'
installed_version = version('pysindy')

if installed_version != REQUIRED_PYSINDY_VERSION:
    raise RuntimeError(
        f'SINDy requires pysindy=={REQUIRED_PYSINDY_VERSION}, '
        f'but pysindy=={installed_version} is installed.'
    )

import pysindy as ps
from .sindy_rollout import causal_prediction, load_coefficients, select_coefficients, target_rows

def SINDyPI_library(t_train):

    library_functions = [
        ]
    x_dot_library_functions = [
        lambda a,b,c,d : a,
        lambda a,b,c,d : b,
        lambda a,b,c,d : c,
        lambda a,b,c,d : d
        ]
    library_function_names = [
        lambda a,b,c,d : a,
        lambda a,b,c,d : b,
        lambda a,b,c,d : c,
        lambda a,b,c,d : d
        ]
    sindy_library_output = ps.SINDyPILibrary(
        library_functions=library_functions,
        x_dot_library_functions = x_dot_library_functions,
        function_names = library_function_names,
        t = t_train,
    )
    return sindy_library_output

def SINDyPI_library_single(t_train):

    library_functions = [
        ]
    x_dot_library_functions = [
        lambda a,b : a,
        lambda a,b : b
        ]
    library_function_names = [
        lambda a,b: a,
        lambda a,b: b
        ]
    sindy_library_output = ps.SINDyPILibrary(
        library_functions=library_functions,
        x_dot_library_functions = x_dot_library_functions,
        function_names = library_function_names,
        t = t_train,
    )
    return sindy_library_output

def SINDyPI_library_VT(t_train):

    library_functions = [
        ]
    x_dot_library_functions = [

        lambda a,b,c,d,e,f : d,
        lambda a,b,c,d,e,f : e,
        lambda a,b,c,d,e,f : f,
        ]
    library_function_names = [

        lambda a,b,c,d,e,f : d,
        lambda a,b,c,d,e,f : e,
        lambda a,b,c,d,e,f : f,
        ]
    sindy_library_output = ps.SINDyPILibrary(
        library_functions=library_functions,
        x_dot_library_functions = x_dot_library_functions,
        function_names = library_function_names,
        t = t_train,
    )
    return sindy_library_output

def Custom_A():
    library_functions = [
        lambda x0,x1,x2,x3: np.cos(x0),
        lambda x0,x1,x2,x3: np.sin(x0),
        lambda x0,x1,x2,x3: np.cos(x0)*np.sin(x0),
        ]
    library_function_names = [
        lambda x0,x1,x2,x3: "cos("+x0+")",
        lambda x0,x1,x2,x3: "sin("+x0+")",
        lambda x0,x1,x2,x3: "cos("+x0+")*sin("+x0+")",
        ]
    Custom_libraryA1 = ps.CustomLibrary(
        library_functions=library_functions,
        function_names=library_function_names,
        interaction_only=True,
    )

    library_functions = [
        lambda x0,x1,x2,x3: np.cos(x1),
        lambda x0,x1,x2,x3: np.sin(x1),
        lambda x0,x1,x2,x3: np.cos(x1)*np.sin(x1),
        ]
    library_function_names = [
        lambda x0,x1,x2,x3: "cos("+x1+")",
        lambda x0,x1,x2,x3: "sin("+x1+")",
        lambda x0,x1,x2,x3: "cos("+x1+")*sin("+x1+")",
        ]
    Custom_libraryA2 = ps.CustomLibrary(
        library_functions=library_functions,
        function_names=library_function_names,
        interaction_only=True,
    )
    sindy_library = Custom_libraryA1 * Custom_libraryA2 + Custom_libraryA1 + Custom_libraryA2
    return sindy_library

def Custom_A_VT():

    library_functions = [
        lambda x0,x1,x2,x3,x4,x5: np.cos(x0),
        lambda x0,x1,x2,x3,x4,x5: np.sin(x0),
        lambda x0,x1,x2,x3,x4,x5: np.cos(x0)*np.sin(x0),
        ]
    library_function_names = [
        lambda x0,x1,x2,x3,x4,x5: "cos("+x0+")",
        lambda x0,x1,x2,x3,x4,x5: "sin("+x0+")",
        lambda x0,x1,x2,x3,x4,x5: "cos("+x0+")*sin("+x0+")",
        ]
    Custom_libraryA1 = ps.CustomLibrary(
        library_functions=library_functions,
        function_names=library_function_names,
        interaction_only=True,
    )

    library_functions = [
        lambda x0,x1,x2,x3,x4,x5: np.cos(x1),
        lambda x0,x1,x2,x3,x4,x5: np.sin(x1),
        lambda x0,x1,x2,x3,x4,x5: np.cos(x1)*np.sin(x1),
        ]
    library_function_names = [
        lambda x0,x1,x2,x3,x4,x5: "cos("+x1+")",
        lambda x0,x1,x2,x3,x4,x5: "sin("+x1+")",
        lambda x0,x1,x2,x3,x4,x5: "cos("+x1+")*sin("+x1+")",
        ]
    Custom_libraryA2 = ps.CustomLibrary(
        library_functions=library_functions,
        function_names=library_function_names,
        interaction_only=True,
    )

    library_functions = [
        lambda x0,x1,x2,x3,x4,x5: np.cos(x2),
        lambda x0,x1,x2,x3,x4,x5: np.sin(x2),
        lambda x0,x1,x2,x3,x4,x5: np.cos(x2)*np.sin(x2),
        ]
    library_function_names = [
        lambda x0,x1,x2,x3,x4,x5: "cos("+x2+")",
        lambda x0,x1,x2,x3,x4,x5: "sin("+x2+")",
        lambda x0,x1,x2,x3,x4,x5: "cos("+x2+")*sin("+x2+")",
        ]
    Custom_libraryA3 = ps.CustomLibrary(
        library_functions=library_functions,
        function_names=library_function_names,
        interaction_only=True,
    )

    sindy_library = Custom_libraryA2 * Custom_libraryA3 + Custom_libraryA1 * Custom_libraryA3 + Custom_libraryA1 * Custom_libraryA2 + Custom_libraryA3 + Custom_libraryA1 + Custom_libraryA2
    return sindy_library

def Custom_vel():

    library_functions = [
        lambda x0,x1,x2,x3: x2,
        lambda x0,x1,x2,x3: x3,
        lambda x0,x1,x2,x3: x2**2,
        lambda x0,x1,x2,x3: x3**2,
        lambda x0,x1,x2,x3: x2 * x3
        ]
    library_function_names = [
        lambda x0,x1,x2,x3: x2,
        lambda x0,x1,x2,x3: x3,
        lambda x0,x1,x2,x3: x2 +"*"+ x2,
        lambda x0,x1,x2,x3: x3 +"*" + x3,
        lambda x0,x1,x2,x3: x2 +"*" + x3,
        ]
    Custom_libraryw = ps.CustomLibrary(
        library_functions=library_functions,
        function_names=library_function_names,
        interaction_only=True,
        include_bias=True
    )

    sindy_library = Custom_libraryw
    return sindy_library

def Custom_vel_VT():

    library_functions = [
        lambda x0,x1,x2,x3,x4,x5: x3,
        lambda x0,x1,x2,x3,x4,x5: x4,
        lambda x0,x1,x2,x3,x4,x5: x5,
        lambda x0,x1,x2,x3,x4,x5: x3**2,
        lambda x0,x1,x2,x3,x4,x5: x4**2,
        lambda x0,x1,x2,x3,x4,x5: x5**2,

        ]
    library_function_names = [

        lambda x0,x1,x2,x3,x4,x5: x3,
        lambda x0,x1,x2,x3,x4,x5: x4,
        lambda x0,x1,x2,x3,x4,x5: x5,
        lambda x0,x1,x2,x3,x4,x5: x3 +"*"+ x3,
        lambda x0,x1,x2,x3,x4,x5: x4 +"*"+ x4,
        lambda x0,x1,x2,x3,x4,x5: x5 +"*"+ x5,

        ]
    Custom_libraryw = ps.CustomLibrary(
        library_functions=library_functions,
        function_names=library_function_names,
        interaction_only=True,
        include_bias=True
    )

    sindy_library = Custom_libraryw
    return sindy_library

def ScorePlot(lib, model, Train_X):
    lhs_actual = lib.transform(Train_X)
    lhs_predict = model.predict(Train_X)
    scores = []
    for ind in range(lhs_predict.shape[-1]):
        if any(np.isnan(lhs_predict[:,ind])):
            r2 = 0
            scores.append(r2)
        else:
            r2 = r2_score(lhs_actual[:,ind],lhs_predict[:,ind])
            scores.append(r2)
            if r2 >=0.9:
                print(f"score : {r2}, index : {ind}")
                print(lib.get_feature_names()[ind])

def Train_SINDy(Input, Output, Time, config, paths):
    start_time = time.perf_counter()

    nFreq = config['nFreq']
    system = config['example']
    if config['SINDy_method'] != 'sindy-PI':
        raise ValueError('The revised causal evaluation uses SINDy-PI.')
    coefficient_source = config.get('sindy_coefficients')
    if coefficient_source:
        coefficients = load_coefficients(coefficient_source, system, nFreq)
        return _save_causal_prediction(Input, Output, Time, config, paths,
                                       coefficients, None, None, coefficient_source)
    T, X, dX = Time['train'], Input['train'], Output['train']

    if config['library'] == 'general':

        FT = config['general_lib_fts']

        sindy_library_rotation = FT[0](n_frequencies=nFreq)
        lib = sindy_library_rotation.fit(X)

        sindy_library_output = FT[1](T)
        lib = sindy_library_output.fit(X)

        sindy_library_combine = sindy_library_output + sindy_library_rotation * sindy_library_output
        lib = sindy_library_combine.fit(X)
        print("SINDy-PI will be trained with general candidate function names: \n")
        print(lib.get_feature_names(), "\n")

    elif config['library'] == 'custom':

        FT = config['custom_lib_fts']

        sindy_library_A = FT[0]()
        lib = sindy_library_A.fit(X)
        print("Rotational candidate terms:\n")
        print(lib.get_feature_names(), "\n")

        sindy_library_vel = FT[1]()
        lib = sindy_library_vel.fit(X)
        print("velocity candidate terms:\n")
        print(lib.get_feature_names(), "\n")

        sindy_library_output = FT[2](T)
        lib = sindy_library_output.fit(X)
        print("Acceleration candidate terms:\n")
        print(lib.get_feature_names(), "\n")

        sindy_library_combine =  sindy_library_output + sindy_library_A * sindy_library_vel + sindy_library_A * sindy_library_output
        lib = sindy_library_combine.fit(X)
        print("SINDy-PI will be trained with custom candidate function names: \n")
        print(lib.get_feature_names(), "\n")
    else:
        raise ValueError(f"Unknown SINDy library: {config['library']}")

    sindy_opt = ps.SINDyPI(
        threshold=1e-4,
        tol=1e-5,
        thresholder="l1",
        max_iter=6000)
    model = ps.SINDy(optimizer=sindy_opt, feature_library=sindy_library_combine)
    model.fit(X, t=T, x_dot=dX)
    train_time = time.perf_counter() - start_time
    ScorePlot(lib, model, X)
    coefficients = select_coefficients(model.coefficients(), system, nFreq)
    model_directory = Path(paths['model'])
    model_directory.mkdir(parents=True, exist_ok=True)
    coefficient_path = model_directory / (config['method'] + '_coefficients.npz')
    np.savez_compressed(coefficient_path, coefficients=coefficients,
                        target_rows=target_rows(system),
                        original_displayed_feature_names=lib.get_feature_names())
    return _save_causal_prediction(Input, Output, Time, config, paths,
                                   coefficients, model, train_time, coefficient_path)

def _save_causal_prediction(Input, Output, Time, config, paths,
                            coefficients, model, train_time, coefficient_source):
    system = config['example']
    velocity_scale = None
    scaler = None
    if system == 'VT':
        scaler = joblib.load(Path(paths['data']) / 'scaler.pkl')
        velocity_scale = (np.asarray(scaler['Vel']['std']) + 1e-8) * 1e-3
    inference_start = time.perf_counter()
    result = causal_prediction(
        Input['test'], Time['test'], coefficients, system,
        n_frequencies=config['nFreq'],
        start_index=config.get('evaluation_start_index', 20),
        velocity_scale=velocity_scale,
    )
    infer_time = time.perf_counter() - inference_start
    indices = result['target_indices']
    n_outputs = len(target_rows(system))
    reference = np.asarray(Output['test'])[indices, -n_outputs:]
    if system == 'VT':
        reference = (reference * (np.asarray(scaler['Acc']['std']) + 1e-8)
                     + np.asarray(scaler['Acc']['mean'])) * 1e-3
    aligned_time = dict(Time)
    aligned_time['test'] = result['time']
    record = {
        'pred': result['prediction'],
        'input': np.asarray(Input['test'])[result['observation_indices']],
        'output': reference,
        'time': aligned_time,
        'config': config,
        'train_time': train_time,
        'infer_time': infer_time,
        'fitting_performed': model is not None,
        'coefficient_source': str(coefficient_source),
        'coefficients': coefficients,
        'target_rows': target_rows(system),
        **{key: value for key, value in result.items() if key not in ('prediction', 'time')},
    }
    prediction_directory = Path(paths['pred'])
    prediction_directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(record, prediction_directory / (config['method'] + '.joblib'))
    np.savez_compressed(
        prediction_directory / (config['method'] + '_causal.npz'),
        time=result['time'], reference=reference, pred_SINDy_PI=result['prediction'],
        baseline_backward_difference_hold=result['baseline_backward_difference_hold'],
        observation_time=result['observation_time'], target_indices=indices,
        observation_indices=result['observation_indices'], coefficients=coefficients,
        target_rows=target_rows(system), forecast_horizon=result['forecast_horizon'],
        protocol=result['protocol'], acceleration_unit=result['acceleration_unit'],
    )

    return [], [], model

