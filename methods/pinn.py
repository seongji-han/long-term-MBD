
import time

import joblib
import numpy as np
import torch

import deepxde as dde
import deepxde.backend as bkd

def pde(t, x, config):
    if config['example'] == 'single_pendulum':
        x_1 = x[:, 0:1]  
        dx1_t = dde.grad.jacobian(x, t, i=0, j=0)
        dx1_tt = dde.grad.hessian(x, t, i=0, j=0, component=0)

        m, L, c, g = config['mass'], config['length'], config['damping_coef'], config['gravity']
        pde = (m * L * dx1_tt)  + (g * m * torch.sin(x_1)) + ((c * dx1_t) / (m * L)) 

        return pde

    elif config['example'] == 'double_pendulum':
        x_1 = x[:, 0:1]
        x_2 = x[:, 1:2]

        dx1_t = dde.grad.jacobian(x, t, i = 0, j = 0)
        dx2_t = dde.grad.jacobian(x, t, i = 1, j = 0)

        dx1_tt = dde.grad.hessian(x, t, i = 0, j = 0, component = 0)
        dx2_tt = dde.grad.hessian(x, t, i = 0, j = 0, component = 1)

        m1, m2, L1, L2, g = config['mass_1'], config['mass_2'], config['length_1'], config['length_2'], config['gravity']
        pde1 = (m1 + m2) * L1 * dx1_tt + m2 * L2 * dx2_tt * torch.cos(x_1-x_2) + m2 * L2 * dx2_t ** 2 * torch.sin(x_1-x_2) + (m1 + m2) * g * torch.sin(x_1)
        pde2 = m2 * L2 * dx2_tt + m2 * L1 * dx1_tt * torch.cos(x_1-x_2) - m2 * L1 * dx1_t ** 2 * torch.sin(x_1-x_2) + m2 * g * torch.sin(x_2)

        return [pde1, pde2]


def model_angular_acceleration_np(t_np, model):
    pred = model.predict(t_np)
    
    acc = {}
    t = t_np.reshape(-1)
    for k in range(pred.shape[1]):
        acc[k] = np.gradient(np.gradient(pred[:,k], t), t)
    acc = np.vstack(list(acc.values())).T

    return acc

def Train_PINN(Input, Output, Time, config, paths):
    start_time = time.time()

    config['tmax'] = Input['train'].max()
    t_max = config['tmax']

    geom = dde.geometry.Interval(0, t_max)

    dy = lambda t,x: dde.grad.jacobian(x,t) 
    boundary_init = lambda t, on_boundary: on_boundary and np.isclose(t[0], 0) 

    if config['example'] == 'single_pendulum':
        init_theta = dde.icbc.PointSetBC(np.array([0]),np.array([config['init_theta']]).reshape(-1, 1),component=0)
        init_theta_dot = dde.OperatorBC(geom, lambda x, y, _: dy(x, y[:, 0:1]) - config['init_vel'],boundary_init)
        VARIABLES = [init_theta, init_theta_dot]

    elif config['example'] == 'double_pendulum':
        init_d1 = dde.icbc.PointSetBC(np.array([0]), np.array([config['init_theta_1']]).reshape(-1, 1), component=0)
        init_d2 = dde.icbc.PointSetBC(np.array([0]), np.array([config['init_theta_2']]).reshape(-1, 1), component=1)
        init_v1 = dde.OperatorBC(geom, lambda x, y, _: dy(x, y[:, 0:1]) - config['init_vel_1'], boundary_init)
        init_v2 = dde.OperatorBC(geom, lambda x, y, _: dy(x, y[:, 1:2]) - config['init_vel_2'], boundary_init)
        VARIABLES = [init_d1, init_d2, init_v1, init_v2]


    net = dde.maps.FNN(config['layer_size'], config['acti'], config['init'])

    data = dde.data.PDE(
            geom,
            lambda t, x: pde(t,x,config),
            VARIABLES,
            num_domain = 2000,
            num_boundary = 200,
            num_test = 2000)
    model = dde.Model(data, net)

    best_model_name = paths['model']+config['method']   
    
    checker = dde.callbacks.ModelCheckpoint(
                filepath=best_model_name+'.ckpt', 
                verbose=1, 
                save_better_only=True,
                period=config['num_epochs_adam']) 

    checker = [checker]
    if config['example'] == 'double_pendulum': checker = [] 


    model.compile("adam", lr=config['lr'])  
    loss_history, train_state = model.train(epochs=config['num_epochs_adam'], callbacks=checker)
    dde.saveplot(loss_history, train_state, issave=False, isplot=False)

    dde.optimizers.config.set_LBFGS_options(maxiter=config['maxiter_lbfgs'])
    model.compile("L-BFGS")
    loss_history, train_state = model.train()
    dde.saveplot(loss_history, train_state, issave=False, isplot=False)# loss_fname=best_model_name+'_loss.dat', train_fname=best_model_name+'_train.dat', test_fname=best_model_name+'_test.dat')

    end_time = time.time()

    model.save(best_model_name)
    x, y = Input['test'], Output['test']
    infer_time = time.time()
    Pred = model_angular_acceleration_np(x, model)
    infer_time = time.time() - infer_time

    joblib.dump({'pred':Pred, 'input':x, 'output':y, 'time':Time, 'loss_ep':loss_history.steps, 'train_loss':loss_history.loss_train, 'valid_loss':loss_history.loss_test, 'config':config, 'train_time':(end_time-start_time), 'infer_time':infer_time}, paths['pred'] + config['method'] + '.joblib')

    train_losses = {'ep':loss_history.steps, 'loss_train':loss_history.loss_train}
    valid_losses = {'ep':loss_history.steps, 'loss_train':loss_history.loss_test}
    return train_losses, valid_losses, model

