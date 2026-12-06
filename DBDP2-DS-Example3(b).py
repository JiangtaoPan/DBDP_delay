import tensorflow as tf
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # 使用CPU
import numpy as np
import matplotlib.pyplot as plt
import math
import time
import statistics
from tensorflow.keras.layers import Layer, Dense

# 设置随机种子以确保可重复性, 在计算估计量的均值，标准差时注释掉
#tf.random.set_seed(42)
#np.random.seed(42)

class PINNFeedForward(tf.keras.Model):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(PINNFeedForward, self).__init__()
        self.hidden_layer = Dense(hidden_dim, activation='tanh')
        self.output_layer = Dense(output_dim)

    def call(self, inputs):
        x = self.hidden_layer(inputs)
        return self.output_layer(x)

# 使用Adam优化器
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)

# 定义PIDE的参数
r = 0.25; theta = 0.7; T = 1; N = 50; h = T/N; d = 5; tau = 0.3

# ========== 关键改动：自动计算阶段数和每层步数 ==========
K = int(tau / h)
J = int(T / tau)

# 预分配内存和预计算常量
num_points = 1000
T_const = tf.constant(np.ones((num_points, 1)), dtype=tf.float32) * T
I = tf.constant(np.ones((num_points, 1)), dtype=tf.float32)
sqrt_h = math.sqrt(h)

# ========== 动态创建神经网络族 ==========
models = []
for j in range(J + 1):
    num_steps = N - j * K
    stage_models = [PINNFeedForward(input_dim=d, hidden_dim=d+20, output_dim=1)
                    for _ in range(num_steps)]
    models.append(stage_models)

# 初始点改为 [P, d] 张量
x_init = tf.ones((num_points, d), dtype=tf.float32) * (math.pi / 4) # 注意：为了不让乘积快速衰减，初值可以设在合理范围

def pregenerate_random_variables(N, num_points, d):
    all_w = np.random.normal(0, 1, (N, num_points, d)) * sqrt_h
    return tf.constant(all_w, dtype=tf.float32)

# ========== 计算真解梯度和的辅助函数 ==========
def get_exact_grad_sum(X_tensor, t_val):
    # 计算 sum(cos(x_i)cos(x_{i+1}) - sin(x_i)sin(x_{i+1}))
    # 由于是循环索引，我们用 roll 错位一位来实现 x_{i+1}
    cos_x = tf.cos(X_tensor)
    sin_x = tf.sin(X_tensor)
    cos_x_next = tf.roll(cos_x, shift=-1, axis=1)
    sin_x_next = tf.roll(sin_x, shift=-1, axis=1)

    term = cos_x * cos_x_next - sin_x * sin_x_next
    grad_sum = tf.reduce_sum(term, axis=1, keepdims=True) / d
    return grad_sum * tf.exp(r * (T - (T - t_val)))

# ========== 通用的单步训练函数 ==========
def train_step_general(stage, n, X, X_next, w, t_val):
    model = models[stage][n]
    P = tf.shape(X)[0]

    with tf.GradientTape(persistent=True) as tape:
        tape.watch(X)
        y = model(X)

        grad_X = tape.gradient(y, X)
        if grad_X is None:
            grad_X = tf.zeros_like(X)
        S_Grad = tf.reduce_sum(grad_X, axis=1, keepdims=True)

        if n < len(models[stage]) - 1:
            y_next = models[stage][n + 1](X_next)
        else:
            # 新的终端条件: u(T,x) = 1/d * e^{rT} * sum(sin(x_i)cos(x_{i+1}))
            sin_x_next = tf.sin(X_next)
            cos_x_next = tf.cos(tf.roll(X_next, shift=-1, axis=1))
            y_next = math.exp(r * T) * tf.reduce_sum(sin_x_next * cos_x_next, axis=1, keepdims=True) / d

        # 预计算网络输入相关的项
        #sin_sum = tf.reduce_sum(tf.sin(X), axis=1, keepdims=True)
        #cos_sum = tf.reduce_sum(tf.cos(X), axis=1, keepdims=True)

        # ========== 通用化的延迟项逻辑 ==========
        # 计算精确解相关项 (用于分母)
        t_delay = t_val + (stage + 1) * tau * I
        exact_delay_val = tf.exp(r * (T - (T - t_delay))) \
                           * tf.reduce_sum(tf.sin(X) * tf.cos(tf.roll(X, shift=-1, axis=1)), axis=1, keepdims=True) / d

        if stage < J:

            max_idx_next_stage = N - (stage + 1) * K - 1
            if n <= max_idx_next_stage:
                delay_term = tf.reshape(models[stage + 1][n](X), [P, 1])
            else:
                # 由 phi 给出
                delay_term = exact_delay_val

            exact_grad_sum_now = get_exact_grad_sum(X, t_val)

            # 按照新的 PDE 公式构建 f
            term1 = -r * y

            term2 = tf.sin(delay_term) * tf.cos(theta * S_Grad) # 施加f 对 z,v的非线性依赖
            term3 = -tf.sin(exact_delay_val) * tf.cos(theta * exact_grad_sum_now)

            term4 = theta ** 2 * math.exp(-r * tau) * delay_term

            f = term1 + term2 + term3 + term4
        else:
            exact_grad_sum_now = get_exact_grad_sum(X, t_val)

            term1 = -r * y

            term3 = tf.sin(exact_delay_val) * (tf.cos(theta * S_Grad) - tf.cos(theta * exact_grad_sum_now)) # 施加f 对 z,v的非线性依赖

            term4 = theta ** 2 * math.exp(-r * tau) * exact_delay_val

            f = term1 + term3 + term4

        grad_w_sum = tf.reduce_sum(grad_X * theta * w, axis=1, keepdims=True)
        pde_loss = y - h * f + grad_w_sum - y_next
        loss_value = tf.reduce_mean(tf.square(pde_loss))

    grads = tape.gradient(loss_value, model.trainable_variables)
    grads = [tf.clip_by_value(grad, -1, 1) for grad in grads]
    optimizer.apply_gradients(zip(grads, model.trainable_variables))

    del tape
    return loss_value

# ========== 通用的阶段训练函数 ==========
def train_stage(stage, X, all_w):
    num_steps = len(models[stage])
    for n in range(num_steps - 1, -1, -1):
        dummy_tensor = tf.ones((1, d), dtype=tf.float32)
        _ = models[stage][n](dummy_tensor)

        if n < num_steps - 1:
            Iteration = 450
            models[stage][n].set_weights(models[stage][n + 1].get_weights())
            optimizer.learning_rate.assign(0.0005)
        else:
            Iteration = 6000
            optimizer.learning_rate.assign(0.0005)

        t_val = tf.constant(np.ones((num_points, 1)) * (n * h), dtype=tf.float32)

        for iteration in range(Iteration):
            if n < num_steps - 1:
                if iteration > 0 and iteration % 150 == 0:
                    current_lr = optimizer.learning_rate.numpy()
                    optimizer.learning_rate.assign(current_lr * 0.5)
            else:
                if iteration > 0 and iteration % 2000 == 0:
                    current_lr = optimizer.learning_rate.numpy()
                    optimizer.learning_rate.assign(current_lr * 0.5)

            x = X[n]
            x_next = X[n + 1]
            w = all_w[n]

            loss_value = train_step_general(stage, n, x, x_next, w, t_val)

# ========== 参数训练过程 ==========
start_time = time.time()
epochs = 1
for epoch in range(epochs):
    all_w = pregenerate_random_variables(N + 1, num_points, d)
    X = [x_init]
    for k in range(N + 1):
        x = X[-1]
        x_next = x + theta * all_w[k]
        X.append(x_next)

    for stage in range(J, -1, -1):
        start_idx = stage * K
        stage_X = X[start_idx:]
        stage_w = all_w[start_idx:]
        train_stage(stage, stage_X, stage_w)

end_time = time.time()
print(f"Training completed in {end_time - start_time:.2f} seconds")

# ========== 误差可视化, 绘图 ==========
def simulate_Y(T=1, N=100, d=100, num_simulations=1):
    t = np.linspace(0, T, N+1)
    X_true = np.ones((N+1, d)) * (math.pi / 4)
    Y_pred = np.zeros(N+1)
    Y_true = np.zeros(N+1)

    for i in range(N+1):
        # 真实解 1/d * sum(sin(x_i)cos(x_{i+1}))
        X_np = X_true[i]
        true_val = np.sum(np.sin(X_np) * np.cos(np.roll(X_np, -1))) / d
        Y_true[i] = np.exp(r * (T - (T - i * h))) * true_val

        x_input = tf.constant(X_true[i].reshape(1, d), dtype=tf.float32)
        Y_pred[i] = models[0][min(i, N-1)](x_input).numpy()

        if i < N:
            w_val = np.sqrt(h) * np.random.normal(0, 1, d)
            X_true[i+1] = X_true[i] + theta * w_val

    return t, X_true, Y_pred, Y_true


# 绘图函数,Yt
def plot_results_Yt(num_simulations=1):
    plt.figure(figsize=(12, 8))

    for i in range(num_simulations):
        t, X_true, Y_pred, Y_true = simulate_Y(T=1, N=50, d=5, num_simulations=1)

        if i == 0:
            plt.plot(t, Y_pred, 'r--', alpha=0.7, label='Predicted Y')
            plt.plot(t, Y_true, 'b-', alpha=0.7, label='True Y')
        else:
            plt.plot(t, Y_pred, 'r--', alpha=0.7)
            plt.plot(t, Y_true, 'b-', alpha=0.7)

    plt.xlabel('s')
    plt.ylabel('Ys')
    plt.grid(True)
    plt.legend()
    plt.show()

# 执行绘图
plot_results_Yt(num_simulations=10)

mean = statistics.mean(data)
# 样本标准差（除以 n-1）
std_sample = statistics.stdev(data)
# 总体标准差（除以 n）
std_pop = statistics.pstdev(data)