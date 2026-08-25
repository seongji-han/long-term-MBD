import numpy as np

maxep = 2000

def set_config(Example, Method, config=None):
    if config is None:
        config = {}

    if Method == 'SINDy':
        import pysindy as ps
        from methods.sindy import (
            SINDyPI_library,
            SINDyPI_library_single,
            SINDyPI_library_VT,
            Custom_A,
            Custom_A_VT,
            Custom_vel,
            Custom_vel_VT,
        )

    if ('single_pendulum' in Example) or ('VT' in Example):
        s = Example.split('_')
        config['noise_level'] = s[-1]
        Example = "_".join(s[:-1])

    if 'double_pendulum' in Example:
        s = Example.split('_')
        config['chaotic_existence'] = s[-1]
        config['noise_level'] = s[-2]
        Example = "_".join(s[:-2])

    ############################################################
    if Example == 'single_pendulum':

        config['example'] = Example
        config['method'] = Method
        
        config['output_size'] = 1 ## acceleration 
        config['data_acc_ind'] = [2]  ## From the whole dynamic data (u, u', u''), take the acceleration only (2:u'')
        config['str_dynamics_all'] = ['u', 'dot(u)', 'ddot(u)']

        config['damping_coef'] = 0.3
        
        config['mass'] = 1  
        config['length'] = 1  
        config['gravity'] = 9.81    

        config['init_theta'] = 0.5 
        config['init_vel'] = 0.5

        if Method == 'MLP':
            
            config['input_size'] = 1
            config['hidden_size'] = [50,50]
            config['num_epochs'] = maxep # 500
            config['lr'] = 5e-3

        elif Method == 'LSTM':

            config['input_size'] = config['output_size'] #the number of variable for input. Here, we let (input variable = output variable). Just the time instants for input/output are different. 
            config['seq_len'] = 20
            config['num_layers'] = 2 
            config['hidden_size'] = 50
            
            config['num_epochs'] = maxep 
            config['lr'] = 1e-3
            config['batch_size'] = 32

        elif Method == 'PINN':

            config['layer_size'] = [1] + [64] * 5 + [1]
            config['acti'] = 'Tanh'
            config['init'] = "Glorot uniform"
            config['lr'] = 1e-3
            config['num_epochs_adam'] = maxep
            config['maxiter_lbfgs'] = 15000

        elif Method == 'NeuralODE':

            config['seed'] = 42
            config['uniform'] = True

            config['lr'] = 5e-4
            config['n_iterations'] = 10000
            config['hidden_dim'] = 128

            config['batch_size'] = 32
            config['batch_time'] = 20
            config['weight_decay'] = 1e-5
            config['training_mode'] = True

        elif Method == 'NeuralODEextended':

            config['uniform'] = True
            config['lr'] = 1e-3
            config['num_epochs'] = 10000
            config['hidden_dim'] = 128
            config['data_acc_ind'] = [0, 1, 2]


        elif Method == 'SINDy':

            config['library'] = 'general'
            config['nFreq'] = 4
            config['SINDy_method'] = ['sindy-PI', 'sindy'][0]
            config['library'] = 'general'
            config['general_lib_fts'] = [ps.FourierLibrary, SINDyPI_library_single]
            config['custom_lib_fts'] = []

            config['acc_ind_for_pred'] = 1 ##the acceleration index (velocity index = 0, acceleration index = 1)
    
    ############################################################
    elif Example == 'double_pendulum':
        """ Double pendulum example only considers clean (i.e., without noise) data """

        config['example'] = Example
        config['method'] = Method
        
        config['output_size'] = 2  # angular acceleration (alpha1, alpha2)
        config['data_acc_ind'] = [2,5]  ## From the whole dynamic data (u, v, u', v', u'', v''), take the acceleration only (2:u'', 6:v'')
        config['str_dynamics_all'] = ['u', 'dot(u)', 'ddot(u)', 'v', 'dot(v)', 'ddot(v)']

        if config['chaotic_existence'] == 'weak':
            config['mass_1'] = 2.0
            config['mass_2'] = 0.5
            config['length_1'] = 1.0
            config['length_2'] = 2.0
            config['init_theta_1'] = 0.1        
            config['init_vel_1'] = 0.0          
            config['init_theta_2'] = 0.05       
            config['init_vel_2'] = 0.0          

        elif config['chaotic_existence'] == 'moderate':
            config['mass_1'] = 2.0
            config['mass_2'] = 0.5
            config['length_1'] = 1.0
            config['length_2'] = 2.0
            config['init_theta_1'] = 1.0       
            config['init_vel_1'] = 0.0         
            config['init_theta_2'] = 0.5       
            config['init_vel_2'] = 0.3         

        elif config['chaotic_existence'] == 'strong':
            config['mass_1'] = 1.0
            config['mass_2'] = 2.0
            config['length_1'] = 2.0
            config['length_2'] = 1.0
            config['init_theta_1'] = np.pi    
            config['init_vel_1'] = 0.         
            config['init_theta_2'] = np.pi/2.   
            config['init_vel_2'] = 0.         

        config['gravity'] = 9.81    
        config['b1'] = 0
        config['b2'] = 0


        if Method == 'MLP':
        
            config['input_size'] = 1 
            
            config['hidden_size'] = [50, 50]
            config['num_epochs'] = maxep #200
            config['lr'] = 1e-3

        elif Method == 'LSTM':

            config['input_size'] = config['output_size'] #the number of variable for input. Here, we let (input variable = output variable). Just the time instants for input/output are different. 

            config['seq_len'] = 20
            config['num_layers'] = 2 
            config['hidden_size'] = 50
            
            config['num_epochs'] = maxep #200
            config['lr'] = 1e-3
            config['batch_size'] = 32

        elif Method == 'PINN':
                        
            config['input_size'] = 1 # time

            config['layer_size'] = [config['input_size']] + [64]*10 + [config['output_size']]
            config['acti'] = 'tanh'
            config['init'] = "Glorot uniform"
            config['lr'] = 1e-3
            config['num_epochs_adam'] = 15000 #12000
            config['maxiter_lbfgs'] = 5000

        elif Method == 'NeuralODE':

            config['seed'] = 10
            config['uniform'] = True

            config['lr'] = 5e-4
            config['num_epochs'] = 10000
            config['hidden_dim'] = 256

            config['batch_size'] = 32
            config['batch_time'] = 20
            config['weight_decay'] = 1e-5
            config['training_mode'] = True

            # Indices in the combined [time, state] array
            config['dynamic_index_to_use'] = [1, 2, 3, 4, 5, 6]

        elif Method == 'NeuralODEextended':

            config['uniform'] = True
            config['lr'] = 5e-4
            config['hidden_dim'] = 256
            config['num_epochs'] = 10000
            config['data_acc_ind'] = list(range(6))


        elif Method == 'SINDy':

            config['nFreq'] = 5
            config['SINDy_method'] = ['sindy-PI', 'sindy'][0]
            config['library'] = ['general', 'custom'][1]
            config['general_lib_fts'] = [ps.FourierLibrary, SINDyPI_library]
            config['custom_lib_fts'] = [Custom_A, Custom_vel, SINDyPI_library]

            config['acc_ind_for_pred'] = [2,3] ##the acceleration index (velocity index = 0,1, acceleration index = 2,3)

    
    ############################################################        
    elif Example == 'VT':
        """ Double pendulum example only considers clean (i.e., without noise) data """

        config['example'] = Example
        config['method'] = Method
        
        config['output_size'] = 3  # 3 angular accelerations (Acc_TX, Acc_TY, Acc_TZ)
        config['data_acc_ind'] = [2,5,8]  ## From the whole dynamic data (u, u', 2:u'', v, v', 5:v'', w, w', 8:w''), take the acceleration only (2:u'', 5:v'', 8:w'')
        config['str_dynamics_all'] = ['u', 'dot(u)', 'ddot(u)', 'v', 'dot(v)', 'ddot(v)', 'w', 'dot(w)', 'ddot(w)']

        if Method == 'MLP':
            
            config['input_size'] = 1 
            
            config['hidden_size'] = [128, 128, 128, 128]
            config['num_epochs'] = maxep 
            config['lr'] = 1e-3

        elif Method == 'LSTM':

            config['input_size'] = config['output_size'] #the number of variable for input. Here, we let (input variable = output variable). Just the time instants for input/output are different. 

            config['seq_len'] = 20
            config['num_layers'] = 3
            config['hidden_size'] = 128
            
            config['num_epochs'] = maxep
            config['lr'] = 1e-3
            config['batch_size'] = 32

        elif Method == 'PINN':
            print("We don't apply PINN method for this example")

        elif Method == 'NeuralODE':

            config['seed'] = 10

            config['lr'] = 1e-3
            config['n_iterations'] = 2000
            config['hidden_dim'] = 128

            config['batch_size'] = 128
            config['batch_time'] = 20

            # config['training_mode'] = True
            # config['wide_time_range'] = False
            config['time_scaled'] = True
            config['time_scale_factor'] = 10.0 / 0.25  

            config['uniform'] = True


        elif Method == 'SINDy':

            config['nFreq'] = 5
            config['SINDy_method'] = ['sindy-PI', 'sindy'][0]
            config['library'] = ['general', 'custom'][1]
            config['acc_ind_for_pred'] = [3, 4, 5]
            config['custom_lib_fts'] = [
                Custom_A_VT,
                Custom_vel_VT,
                SINDyPI_library_VT,
            ]
            config['general_lib_fts'] = [
                ps.FourierLibrary,
                SINDyPI_library_VT,
            ]

        else:
            print('Examples setting is not specified.')
            input('')

    return config
