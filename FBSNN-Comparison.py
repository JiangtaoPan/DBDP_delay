import tensorflow as tf
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # 使用CPU
import numpy as np
import matplotlib.pyplot as plt
import math
import time
from tensorflow.keras.layers import Layer, Dense

# ==========================================
# 1. 通用网络结构定义
# ==========================================
class CustomMultiLayerNetwork(Layer):
    def __init__(self, hidden_dims, output_dim=1, activation='tanh'):
        super(CustomMultiLayerNetwork, self).__init__()
        self.hidden_layers = [Dense(dim, activation=activation) for dim in hidden_dims]
        self.output_layer = Dense(output_dim, activation=None)

    def call(self, inputs):
        x = inputs
        for layer in self.hidden_layers:
            x = layer(x)
        return self.output_layer(x)

class PINNMultiLayer(tf.keras.Model):
    def __init__(self, input_dim, hidden_dims, output_dim=1, activation='tanh'):
        super(PINNMultiLayer, self).__init__()
        self.network = CustomMultiLayerNetwork(hidden_dims, output_dim, activation)

    def call(self, inputs):
        return self.network(inputs)

# ==========================================
# 2. 通用 FBSNN-DS 算法框架
# ==========================================
class GeneralFBSNN:
    def __init__(self, config, pde_functions,initial_lr):
        """
        config: 包含所有超参数的字典 (如 N, num_points, T, tau, d, lr, epochs等)
        pde_functions: 包含特定 PDE 的 b, sigma, f, phi, exact_grad_sum 等函数的对象或字典
        """
        self.cfg = config
        self.pde = pde_functions

        self.N = config['N']
        self.h = config['T'] / self.N
        self.d = config['d']
        self.tau = config['tau']
        self.K = int(self.tau / self.h)
        self.J = int(config['T'] / self.tau)
        self.num_points = config['num_points']

        # 预分配常量
        self.T_const = tf.constant(np.ones((self.num_points, 1)), dtype=tf.float32) * config['T']
        self.I = tf.constant(np.ones((self.num_points, 1)), dtype=tf.float32)
        self.sqrt_h = math.sqrt(self.h)

        # 优化器
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=config.get('lr', initial_lr))

        # 动态创建多阶段时空网络
        self.models = []
        for j in range(self.J + 1):
            model = PINNMultiLayer(input_dim=self.d + 1, hidden_dims=config['hidden_dims'], output_dim=1)
            self.models.append(model)

    def pregenerate_random_variables(self):
        all_w = np.random.normal(0, 1, (self.N + 1, self.num_points, self.d)) * self.sqrt_h
        return tf.constant(all_w, dtype=tf.float32)

    def generate_forward_paths(self):
        """生成前向 SDE 轨迹"""
        x_init_np = np.random.normal(self.cfg.get('x_init_mean', 0.0), self.sqrt_h * math.sqrt(self.cfg.get('x_init_var', 2)), (self.num_points, self.d))
        x_init = tf.constant(x_init_np, dtype=tf.float32)
        all_w = self.pregenerate_random_variables()

        X = [x_init]
        for k in range(self.N + 1):
            x = X[-1]
            b_val = self.pde.b(x)
            sigma_val = self.pde.sigma(x)
            x_next = x + b_val * self.h + sigma_val * all_w[k]
            X.append(x_next)
        return X, all_w

    def compute_stage_loss(self, stage, X, all_w):
        """计算单阶段总 Loss"""
        num_steps = self.N - stage * self.K
        loss_value = 0.0

        with tf.GradientTape(persistent=True) as tape:
            for n in range(num_steps):
                t_val = tf.constant(np.ones((self.num_points, 1)) * (n * self.h), dtype=tf.float32)
                x = X[n]
                x_next = X[n + 1]
                w = all_w[n]

                tape.watch(x)
                inputs = tf.concat([x, t_val], axis=1)
                y = self.models[stage](inputs)

                grad_X = tape.gradient(y, x)
                if grad_X is None:
                    grad_X = tf.zeros_like(x)

                # 获取梯度和 (z)
                SZ = tf.reduce_sum(grad_X, axis=1, keepdims=True)

                t_next = tf.constant(np.ones((self.num_points, 1)) * ((n + 1) * self.h), dtype=tf.float32)
                inputs_next = tf.concat([x_next, t_next], axis=1)

                if n < num_steps - 1:
                    y_next = self.models[stage](inputs_next)
                else:
                    y_next = self.pde.terminal_condition(x_next)

                # 获取 PDE 相关的项
                b_val = self.pde.b(x)
                sigma_val = self.pde.sigma(x)

                # 延迟项处理
                if stage < self.J:
                    max_idx = self.N - (stage + 1) * self.K - 1
                    if n <= max_idx:
                        inputs_delay = tf.concat([x, t_val + (stage + 1) * self.tau * self.I], axis=1)
                        delay_term = self.models[stage + 1](inputs_delay)
                    else:
                        delay_term = self.pde.exact_delay(t_val, x, stage + 1)

                    f_val = self.pde.f(t_val, x, y, SZ, delay_term, stage, self.cfg)
                else:
                    delay_phi = self.pde.exact_delay(t_val, x, stage + 1)
                    f_val = self.pde.f(t_val, x, y, SZ, delay_phi, stage, self.cfg)

                grad_w_sum = tf.reduce_sum(grad_X * sigma_val * w, axis=1, keepdims=True)

                pde_loss = y - self.h * f_val + grad_w_sum - y_next
                loss_value += tf.reduce_mean(tf.square(pde_loss))

        del tape
        return loss_value

    def train(self):
        """主训练循环"""
        start_time = time.time()
        X, all_w = self.generate_forward_paths()

        for stage in range(self.J, -1, -1):
            print(f"Training Stage {stage}...")
            start_idx = stage * self.K
            stage_X = X[start_idx:]
            stage_w = all_w[start_idx:]

            # 训练超参数控制
            iterations = self.cfg['iterations_terminal'] if stage == self.J else self.cfg['iterations_subsequent']
            self.optimizer.learning_rate.assign(self.cfg.get('lr', 0.0005)) # 以0.0005为例，可选其它值

            for it in range(iterations):
                if it > 0 and it % self.cfg.get('decay_steps', 100) == 0:
                    current_lr = self.optimizer.learning_rate.numpy()
                    self.optimizer.learning_rate.assign(current_lr * 0.5)

                with tf.GradientTape() as tape:
                    loss = self.compute_stage_loss(stage, stage_X, stage_w)

                grads = tape.gradient(loss, self.models[stage].trainable_variables)
                grads = [tf.clip_by_value(grad, -1, 1) for grad in grads]
                self.optimizer.apply_gradients(zip(grads, self.models[stage].trainable_variables))

        print(f"Training completed in {time.time() - start_time:.2f} seconds")

# ==========================================
# 3. 使用示例（以 Example 2 为例）
# ==========================================
if __name__ == "__main__":
    # 用户自定义 PDE 函数类
    class ExamplePDE:
        def b(self, x): return 0.5 * tf.reduce_sum(tf.sin(x), axis=-1, keepdims=True)
        def sigma(self, x): return 1.0 + 0.5 * tf.reduce_sum(tf.sin(x), axis=-1, keepdims=True)

        def terminal_condition(self, x):
            return tf.reduce_sum(tf.sin(x), axis=1, keepdims=True)

        def exact_delay(self, t_val, x, stage_plus_1):
            # 延迟项精确解
            return tf.exp(-0.5 * (1 - t_val - stage_plus_1 * 0.22)) * tf.reduce_sum(tf.sin(x), axis=1, keepdims=True)

        def f(self, t_val, x, y, SZ, delay_term, stage, cfg):
            # 生成器 f 的具体实现
            r = 0.5
            a, b = 1.0, 0.5
            sin_sum = tf.reduce_sum(tf.sin(x), axis=1, keepdims=True)
            cos_sum = tf.reduce_sum(tf.cos(x), axis=1, keepdims=True)
            sigma_val = a + b * sin_sum

            f_base = -b * sin_sum * cos_sum * tf.exp(-r * (cfg['T'] - t_val - stage * cfg['tau'])) \
                     + tf.cos(sigma_val * SZ) - tf.cos(sigma_val * cos_sum * tf.exp(-r * (cfg['T'] - t_val - stage * cfg['tau'])))

            if stage < cfg['J']:
                return f_base + 0.5 * sigma_val**2 * tf.exp(-r * cfg['tau']) * tf.exp(-r * (cfg['T'] - t_val - (stage + 1) * cfg['tau'])) * sin_sum \
                       - r * tf.exp(-r * cfg['tau']) * delay_term
            else:
                return f_base + (0.5 * sigma_val**2 - r) * tf.exp(-r * cfg['tau']) * delay_term

    # 1. 定义参数配置
    config = {
        'T': 1.0, 'N': 100, 'd': 1, 'tau': 0.22, 'num_points': 1000,
        'hidden_dims': [21, 21], 'lr': 0.0005,
        'iterations_terminal': 300, 'iterations_subsequent': 300, 'decay_steps': 100
    }

    # 2. 实例化 PDE 和 通用 FBSNN
    my_pde = ExamplePDE()
    fbsnn = GeneralFBSNN(config, my_pde)

    # 3. 开始训练（内部自动进行误差计算，去掉了所有画图逻辑）
    fbsnn.train()