def get_trainer(method, example):
    if method == 'MLP':
        from .mlp import Train_MLP
        return Train_MLP

    if method == 'LSTM':
        from .lstm import Train_LSTM
        return Train_LSTM

    if method == 'PINN':
        from .pinn import Train_PINN
        return Train_PINN

    if method == 'NeuralODE':
        if example == 'single_pendulum':
            from .neural_ode_singlependulum import Train_NeuralODE
            return Train_NeuralODE

        if example == 'double_pendulum':
            from .neural_ode_doublependulum import Train_NeuralODE
            return Train_NeuralODE

        if example == 'VT':
            from .neural_ode_vt import Train_NeuralODE
            return Train_NeuralODE

        raise ValueError(
            f'Neural ODE is not yet configured for example: {example}'
        )

    if method == 'SINDy':
        from .sindy import Train_SINDy
        return Train_SINDy

    raise ValueError(f'Unknown method: {method}')
