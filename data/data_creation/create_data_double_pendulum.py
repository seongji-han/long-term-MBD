import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

def get_paths(config, makedirs=True, folders=['data']):
    paths = {}
    example = config['example']  # "double_pendulum"
    state = config['chaotic_existence']
    noise = config['noise_level']  # 예: 'clean' 또는 'noise40%'
    
    for folder in folders:
        path = os.path.join('.', folder, example, state, noise)
        if makedirs:
            os.makedirs(path, exist_ok=True)
        paths[folder] = path
    return paths

class DoublePendulum:
    def __init__(self, m1, m2, L1, L2, g, c=0.0, noise_level=0.0):
        self.m1 = m1
        self.m2 = m2
        self.L1 = L1
        self.L2 = L2
        self.g = g
        self.c = c
        self.noise_level = noise_level
        
        self.data_type = 'clean' if noise_level == 0.0 else f'noise_{int(noise_level*100)}%'
        
        self.t = None
        self.theta1 = None
        self.omega1 = None
        self.theta2 = None
        self.omega2 = None
        self.alpha1 = None
        self.alpha2 = None
        
        self.theta1_noisy = None
        self.omega1_noisy = None
        self.theta2_noisy = None
        self.omega2_noisy = None
        self.alpha1_noisy = None
        self.alpha2_noisy = None
        
        self.train_data = None
        self.valid_data = None
        self.test_data = None

    def ode(self, state, t):
        theta1, omega1, theta2, omega2 = state
        delta = theta1 - theta2
        
        denom = 2*self.m1 + self.m2 - self.m2 * np.cos(2*delta)
        dtheta1 = omega1
        dtheta2 = omega2
        
        domega1 = (
            -self.g*(2*self.m1+self.m2)*np.sin(theta1)
            - self.m2*self.g*np.sin(theta1-2*theta2)
            - 2*np.sin(delta)*self.m2*(omega2**2*self.L2 + omega1**2*self.L1*np.cos(delta))
        ) / (self.L1 * denom) - self.c*omega1
        
        domega2 = (
            2*np.sin(delta)*(omega1**2*self.L1*(self.m1+self.m2)
            + self.g*(self.m1+self.m2)*np.cos(theta1)
            + omega2**2*self.L2*self.m2*np.cos(delta))
        ) / (self.L2 * denom) - self.c*omega2
        
        return [dtheta1, domega1, dtheta2, domega2]

    def generate_data(self, theta1_0, omega1_0, theta2_0, omega2_0, stoptime=10.0, numpoints=5000):
        """
        주어진 초기 조건으로 이중 진자 운동 데이터를 생성합니다.
        """
        self.t = np.linspace(0, stoptime, numpoints)
        initial_conditions = [theta1_0, omega1_0, theta2_0, omega2_0]
        solution = odeint(self.ode, initial_conditions, self.t)
        self.theta1 = solution[:, 0]
        self.omega1 = solution[:, 1]
        self.theta2 = solution[:, 2]
        self.omega2 = solution[:, 3]
        
        self.alpha1 = np.gradient(self.omega1, self.t)
        self.alpha2 = np.gradient(self.omega2, self.t)
        
        self._add_noise()
        return (self.theta1, self.omega1, self.alpha1,
                self.theta2, self.omega2, self.alpha2)

    def _add_noise(self):
        """가우시안 노이즈 추가"""
        if self.noise_level > 0:
            amps = {
                'theta1': np.max(np.abs(self.theta1)),
                'omega1': np.max(np.abs(self.omega1)),
                'alpha1': np.max(np.abs(self.alpha1)),
                'theta2': np.max(np.abs(self.theta2)),
                'omega2': np.max(np.abs(self.omega2)),
                'alpha2': np.max(np.abs(self.alpha2))
            }
            np.random.seed(42)
            self.theta1_noisy = self.theta1 + np.random.normal(0, self.noise_level * amps['theta1'], self.theta1.shape)
            self.omega1_noisy = self.omega1 + np.random.normal(0, self.noise_level * amps['omega1'], self.omega1.shape)
            self.alpha1_noisy = self.alpha1 + np.random.normal(0, self.noise_level * amps['alpha1'], self.alpha1.shape)
            
            self.theta2_noisy = self.theta2 + np.random.normal(0, self.noise_level * amps['theta2'], self.theta2.shape)
            self.omega2_noisy = self.omega2 + np.random.normal(0, self.noise_level * amps['omega2'], self.omega2.shape)
            self.alpha2_noisy = self.alpha2 + np.random.normal(0, self.noise_level * amps['alpha2'], self.alpha2.shape)
        else:
            self.theta1_noisy = self.theta1.copy()
            self.omega1_noisy = self.omega1.copy()
            self.alpha1_noisy = self.alpha1.copy()
            
            self.theta2_noisy = self.theta2.copy()
            self.omega2_noisy = self.omega2.copy()
            self.alpha2_noisy = self.alpha2.copy()

    def split_data(self, train_size=1000, valid_size=200, test_size=1000, timestep=5):
        """
        데이터를 학습, 검증, 테스트 세트로 분할합니다.
        학습/검증은 noisy 데이터를, 테스트는 clean 데이터를 사용합니다.
        데이터는 시간 및 두 진자의 (각도, 각속도, 각가속도) 7열로 구성됩니다.
        """
        if self.t is None:
            raise ValueError("먼저 generate_data()를 호출하세요.")
        
        data_noisy = np.column_stack((
            self.t,
            self.theta1_noisy,
            self.omega1_noisy,
            self.alpha1_noisy,
            self.theta2_noisy,
            self.omega2_noisy,
            self.alpha2_noisy
        ))
        data_clean = np.column_stack((
            self.t,
            self.theta1,
            self.omega1,
            self.alpha1,
            self.theta2,
            self.omega2,
            self.alpha2
        ))
        
        train_indices = np.arange(0, train_size * timestep, timestep)
        valid_indices = np.arange(1, 1 + valid_size * timestep * 5, timestep * 5)
        test_indices  = np.arange(2, 2 + test_size * timestep, timestep)
        
        self.train_data = data_noisy[train_indices]
        self.valid_data = data_noisy[valid_indices]
        self.test_data  = data_clean[test_indices]
        
        print("\n[데이터 분할 정보]")
        print(f"  Train: {len(self.train_data)} 샘플, 시간 범위: [{self.train_data[0,0]:.2f}, {self.train_data[-1,0]:.2f}]")
        print(f"  Valid: {len(self.valid_data)} 샘플, 시간 범위: [{self.valid_data[0,0]:.2f}, {self.valid_data[-1,0]:.2f}]")
        print(f"  Test (Clean): {len(self.test_data)} 샘플, 시간 범위: [{self.test_data[0,0]:.2f}, {self.test_data[-1,0]:.2f}]")
        return self.train_data, self.valid_data, self.test_data

    def plot_data(self, save_dir):
        """
        데이터를 시각화하여 같은 폴더(save_dir)에 data_plot.png로 저장합니다.
        """
        if any(x is None for x in [self.train_data, self.valid_data, self.test_data]):
            raise ValueError("먼저 split_data()를 호출하세요.")
        
        os.makedirs(save_dir, exist_ok=True)
        plt.figure(figsize=(15, 15))
        
        # Train 데이터 플롯
        plt.subplot(3, 1, 1)
        plt.scatter(self.train_data[:, 0], self.train_data[:, 1], s=1, color='blue', label='P1 θ')
        plt.scatter(self.train_data[:, 0], self.train_data[:, 2], s=1, color='cyan', label='P1 ω')
        plt.scatter(self.train_data[:, 0], self.train_data[:, 3], s=1, color='navy', label='P1 α')
        plt.scatter(self.train_data[:, 0], self.train_data[:, 4], s=1, color='red', label='P2 θ')
        plt.scatter(self.train_data[:, 0], self.train_data[:, 5], s=1, color='magenta', label='P2 ω')
        plt.scatter(self.train_data[:, 0], self.train_data[:, 6], s=1, color='darkred', label='P2 α')
        plt.title("Train Data")
        plt.xlabel("Time (s)")
        plt.ylabel("Value")
        plt.legend()
        plt.grid(True)
        
        # Validation 데이터 플롯
        plt.subplot(3, 1, 2)
        plt.scatter(self.valid_data[:, 0], self.valid_data[:, 1], s=1, color='blue', label='P1 θ')
        plt.scatter(self.valid_data[:, 0], self.valid_data[:, 2], s=1, color='cyan', label='P1 ω')
        plt.scatter(self.valid_data[:, 0], self.valid_data[:, 3], s=1, color='navy', label='P1 α')
        plt.scatter(self.valid_data[:, 0], self.valid_data[:, 4], s=1, color='red', label='P2 θ')
        plt.scatter(self.valid_data[:, 0], self.valid_data[:, 5], s=1, color='magenta', label='P2 ω')
        plt.scatter(self.valid_data[:, 0], self.valid_data[:, 6], s=1, color='darkred', label='P2 α')
        plt.title("Validation Data")
        plt.xlabel("Time (s)")
        plt.ylabel("Value")
        plt.legend()
        plt.grid(True)
        
        # Test 데이터 플롯 (Clean 데이터)
        plt.subplot(3, 1, 3)
        plt.scatter(self.test_data[:, 0], self.test_data[:, 1], s=1, color='blue', label='P1 θ')
        plt.scatter(self.test_data[:, 0], self.test_data[:, 2], s=1, color='cyan', label='P1 ω')
        plt.scatter(self.test_data[:, 0], self.test_data[:, 3], s=1, color='navy', label='P1 α')
        plt.scatter(self.test_data[:, 0], self.test_data[:, 4], s=1, color='red', label='P2 θ')
        plt.scatter(self.test_data[:, 0], self.test_data[:, 5], s=1, color='magenta', label='P2 ω')
        plt.scatter(self.test_data[:, 0], self.test_data[:, 6], s=1, color='darkred', label='P2 α')
        plt.title("Test Data (Clean)")
        plt.xlabel("Time (s)")
        plt.ylabel("Value")
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plot_path = os.path.join(save_dir, "data_plot.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"플롯 저장: {plot_path}")



        fig, ax = plt.subplots(2,1,figsize=(12,4))
        ax[0].scatter(self.test_data[:, 0], self.test_data[:, 3], s=1, color='navy', label='P1 α')
        ax[1].scatter(self.test_data[:, 0], self.test_data[:, 6], s=1, color='darkred', label='P2 α')
        for A in ax: 
            A.set_title("Test Data (Clean)")
            A.set_xlabel("Time (s)")
            A.set_ylabel("Acceleration")
            A.legend()
            A.grid(True)
        plot_path = os.path.join(save_dir, "data_plot_acc.png")
        fig.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.show()

    def save_data(self, save_dir):
        if any(x is None for x in [self.train_data, self.valid_data, self.test_data]):
            raise ValueError("먼저 split_data()를 호출하세요.")
        
        os.makedirs(save_dir, exist_ok=True)
        datasets = {
            'train': self.train_data,
            'valid': self.valid_data,
            'test': self.test_data
        }
        
        for name, data in datasets.items():
            in_file = os.path.join(save_dir, f"input_{name}.txt")
            np.savetxt(in_file, data[:, 0:1], header='time', delimiter='\t', comments='')
            out_file = os.path.join(save_dir, f"output_{name}.txt")
            header = 'theta1\tomega1\talpha1\ttheta2\tomega2\talpha2'
            np.savetxt(out_file, data[:, 1:], header=header, delimiter='\t', comments='')
        
        print(f"데이터가 {save_dir}에 저장되었습니다.")

# ----------------------------------------------------------------
# 예제 함수: chaotic 및 moderate 상태에 따른 데이터 생성
# ----------------------------------------------------------------
def double_pen_strong(noise_level=0.0):
    config = {
        'example': 'double_pendulum',
        'chaotic_existence': 'strong',
        'noise_level': 'clean' if noise_level == 0.0 else f"noise{int(noise_level*100)}%"
    }
    paths = get_paths(config, folders=['data'])
    pendulum = DoublePendulum(m1=1.0, m2=2.0, L1=2.0, L2=1.0, g=9.81, c=0.0, noise_level=noise_level)
    pendulum.generate_data(theta1_0=np.pi, omega1_0=0.0, theta2_0=np.pi/2, omega2_0=0.0,
                           stoptime=20.0, numpoints=20010)
    pendulum.split_data(train_size=1000, valid_size=200, test_size=4000, timestep=5)
    pendulum.plot_data(save_dir=paths['data'])
    pendulum.save_data(save_dir=paths['data'])

def double_pen_moderate(noise_level=0.0):
    config = {
        'example': 'double_pendulum',
        'chaotic_existence': 'moderate',
        'noise_level': 'clean' if noise_level == 0.0 else f"noise{int(noise_level*100)}%"
    }
    paths = get_paths(config, folders=['data'])
    pendulum = DoublePendulum(m1=2.0, m2=0.5, L1=1.0, L2=2.0, g=9.81, c=0.0, noise_level=noise_level)
    pendulum.generate_data(theta1_0=1.0, omega1_0=0.0, theta2_0=0.5, omega2_0=0.3,
                           stoptime=20.0, numpoints=20010)
    pendulum.split_data(train_size=1000, valid_size=200, test_size=4000, timestep=5)
    pendulum.plot_data(save_dir=paths['data'])
    pendulum.save_data(save_dir=paths['data'])


def double_pen_weak(noise_level=0.0):
    config = {
        'example': 'double_pendulum',
        'chaotic_existence': 'weak',
        'noise_level': 'clean' if noise_level == 0.0 else f"noise{int(noise_level*100)}%"
    }
    paths = get_paths(config, folders=['data'])

    pendulum = DoublePendulum(m1=2.0, m2=0.5, L1=1.0, L2=2.0, g=9.81, c=0.0, noise_level=noise_level)
    pendulum.generate_data(theta1_0=0.1, omega1_0=0.00, theta2_0=0.05, omega2_0=0.0,
                           stoptime=20.0, numpoints=20010)

    pendulum.split_data(train_size=1000, valid_size=200, test_size=4000, timestep=5)
    pendulum.plot_data(save_dir=paths['data'])
    pendulum.save_data(save_dir=paths['data'])
    print(pendulum.train_data)
    print(pendulum.test_data)


if __name__ == "__main__":
    noise_level = 0.0  # 예: 10% 노이즈

    print("Strong chaos")
    double_pen_chaotic(noise_level=noise_level)

    print("Moderate chaos")
    double_pen_moderate(noise_level=noise_level)

    print("Weak chaos")
    double_pen_weak(noise_level=noise_level)





