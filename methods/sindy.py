import time

import joblib
import numpy as np
from sklearn.metrics import r2_score

from importlib.metadata import version


# pysindy==1.7.2
# numpy==1.26.4
# scipy==1.13.1
# scikit-learn==1.5.2
# cvxpy==1.5.4
# joblib==1.4.2
# setuptools<81

REQUIRED_PYSINDY_VERSION = '1.7.2'
installed_version = version('pysindy')

if installed_version != REQUIRED_PYSINDY_VERSION:
    raise RuntimeError(
        f'SINDy requires pysindy=={REQUIRED_PYSINDY_VERSION}, '
        f'but pysindy=={installed_version} is installed.'
    )## you also need to install cvxpy 

import pysindy as ps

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
        # lambda a,b,c,d,e,f : a,
        # lambda a,b,c,d,e,f : b,
        # lambda a,b,c,d,e,f : c,
        lambda a,b,c,d,e,f : d,
        lambda a,b,c,d,e,f : e,
        lambda a,b,c,d,e,f : f,
        ]
    library_function_names = [
        # lambda a,b,c,d,e,f : a,
        # lambda a,b,c,d,e,f : b,
        # lambda a,b,c,d,e,f : c,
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
    # A1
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
    # A2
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
    # A3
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
    # w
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
    # w
    library_functions = [
        lambda x0,x1,x2,x3,x4,x5: x3,
        lambda x0,x1,x2,x3,x4,x5: x4,
        lambda x0,x1,x2,x3,x4,x5: x5,
        lambda x0,x1,x2,x3,x4,x5: x3**2,
        lambda x0,x1,x2,x3,x4,x5: x4**2,
        lambda x0,x1,x2,x3,x4,x5: x5**2,
        # lambda x0,x1,x2,x3,x4,x5: x3 * x4,
        # lambda x0,x1,x2,x3,x4,x5: x3 * x5,
        # lambda x0,x1,x2,x3,x4,x5: x4 * x5,
        # lambda x0,x1,x2,x3,x4,x5: x3 * x4 * x5,
        ]
    library_function_names = [

        lambda x0,x1,x2,x3,x4,x5: x3,
        lambda x0,x1,x2,x3,x4,x5: x4,
        lambda x0,x1,x2,x3,x4,x5: x5,
        lambda x0,x1,x2,x3,x4,x5: x3 +"*"+ x3,
        lambda x0,x1,x2,x3,x4,x5: x4 +"*"+ x4,
        lambda x0,x1,x2,x3,x4,x5: x5 +"*"+ x5,
        # lambda x0,x1,x2,x3,x4,x5: x3 +"*"+ x4,
        # lambda x0,x1,x2,x3,x4,x5: x3 +"*"+ x5,
        # lambda x0,x1,x2,x3,x4,x5: x4 +"*"+ x5,
        # lambda x0,x1,x2,x3,x4,x5: x3 +"*"+ x4 +"*"+ x5,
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


def get_prediction_SINDy(model, x, n, J):
    """ n = the number of training data samples
        x = data samples to test/get predictions
        J = index for the targeted output  """

    assert(len(x) >= n)
    pred = [np.array(model.predict(x[i:i+n])[:,J]).reshape(n,-1) for i in range(0, n*(len(x)//n), n)]
    
    if len(x) % n > 0:
        pred.append(np.array(model.predict(x[-n:])[:,J]).reshape(n,-1))
        n_duplicate = n - (n*(len(x)//n + 1) - len(x))
        pred[-1] = pred[-1][-n_duplicate:] ## remove the duplicated prediction
    return np.vstack(pred)


def Train_SINDy(Input, Output, Time, config, paths):
    start_time = time.time()

    nFreq = config['nFreq']
    T, X, dX = Time['train'], Input['train'], Output['train']

    if config['library'] == 'general':

        FT = config['general_lib_fts']
        
        # Fourier Library
        sindy_library_rotation = FT[0](n_frequencies=nFreq)
        lib = sindy_library_rotation.fit(X)

        sindy_library_output = FT[1](T)
        lib = sindy_library_output.fit(X)

        # combined library
        sindy_library_combine = sindy_library_output + sindy_library_rotation * sindy_library_output
        lib = sindy_library_combine.fit(X)
        print("SIDNy will be trained with general candidate function names: \n")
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
        print("SIDNy will be trained with custom candidate function names: \n")
        print(lib.get_feature_names(), "\n")
    else:
        raise ValueError(f"Unknown SINDy library: {config['library']}")


    if config['SINDy_method'] == 'sindy':
        sindy_opt = ps.STLSQ(threshold = 0.01, alpha = 0.05, max_iter=6000)
        model = ps.SINDy(optimizer = sindy_opt,feature_library = sindy_library_rotation)

    elif config['SINDy_method'] == 'sindy-PI':
        sindy_opt = ps.SINDyPI(
            threshold=1e-4,
            tol=1e-5,
            thresholder="l1",
            max_iter=6000)

        model = ps.SINDy(
                optimizer = sindy_opt,
                feature_library = sindy_library_combine)

    model.fit(X, t=T, x_dot=dX)
    end_time = time.time()
    ScorePlot(lib, model, X)

    #########################################################################################################
    """ Prediction """
    y = Output['test'] 
    n = Input['train'].shape[0]
    x = Input['test']

    infer_time = time.time()
    J = config['acc_ind_for_pred']
    Pred = get_prediction_SINDy(model, x, n, J)
    assert(Pred.shape[0] == x.shape[0])
    infer_time = time.time() - infer_time

    joblib.dump({'pred':Pred, 'input':x, 'output':y, 'time':Time, 'config':config, 'train_time':(end_time-start_time), 'infer_time':infer_time}, paths['pred'] + config['method'] + '.joblib')

    return [], [], model
    