import tensorflow as tf
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # 使用CPU
import numpy as np
import matplotlib.pyplot as plt
import math
import time
from tensorflow.keras.layers import Layer, Dense

class CustomMultiLayerNetwork(Layer):
    def __init__(self, hidden_dims, output_dim=1, activation='tanh'):
        super(CustomMultiLayerNetwork, self).__init__()
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.activation = activation

        self.hidden_layers = []
        for i, dim in enumerate(hidden_dims):
            self.hidden_layers.append(
                Dense(dim, activation=activation, name=f'hidden_layer_{i+1}')
            )
        self.output_layer = Dense(output_dim, activation=None, name='output_layer')

    def call(self, inputs):
        x = inputs
        for layer in self.hidden_layers:
            x = layer(x)
        return self.output_layer(x)


class PINNMultiLayer(tf.keras.Model):
    def __init__(self, input_dim, hidden_dims, output_dim=1, activation='tanh'):
        super(PINNMultiLayer, self).__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.activation = activation

        self.network = CustomMultiLayerNetwork(
            hidden_dims=hidden_dims,
            output_dim=output_dim,
            activation=activation
        )

    def call(self, inputs):
        return self.network(inputs)

# 使用Adam优化器
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

# 定义DPDE的参数
r = 0.5; a = 1; b = 0.5; T = 1; N = 100; h = T/N; d = 1; tau = 0.22
K = int(tau / h)
J = int(T / tau)

# 预分配内存和预计算常量
num_points = 1000
T_const = tf.constant(np.ones((num_points, 1)), dtype=tf.float32) * T
I = tf.constant(np.ones((num_points, 1)), dtype=tf.float32)
sqrt_h = math.sqrt(h)

# ========== 动态创建多阶段时空网络 ==========
# models[j] 表示第 j 阶段 (j=0, 1, ..., J)
models = []
for j in range(J + 1):
    # 每个阶段使用一个处理 (x,t) 的单一网络
    model = PINNMultiLayer(input_dim=d + 1, hidden_dims=[21, 21], output_dim=1, activation='tanh')
    models.append(model)

def pregenerate_random_variables(N, num_points, d):
    all_w = np.random.normal(0, 1, (N, num_points, d)) * sqrt_h
    return tf.constant(all_w, dtype=tf.float32)


# ========== 计算单阶段总 Loss 函数（严格对齐 DBDP2-DS 逻辑） ==========
def compute_stage_loss(stage, X, all_w):
    """
    计算第 stage 阶段内所有时间步的 BSDE 残差总和
    代码风格严格对齐 DBDP2-DS 的 train_step_general
    """
    num_steps = N - stage * K
    loss_value = 0.0

    with tf.GradientTape(persistent=True) as tape:
        for n in range(num_steps):
            # 获取当前阶段步 n 对应的时间序列
            t_val = tf.constant(np.ones((num_points, 1)) * (n * h), dtype=tf.float32)

            # 因为前面已改为向量化，x 已经是 [P, d] 矩阵
            x = X[n]             # [P, d]
            x_next = X[n + 1]    # [P, d]
            w = all_w[n]         # [P, d]

            # 记录梯度
            tape.watch(x)

            # 拼接输入 (x, t)
            inputs = tf.concat([x, t_val], axis=1)
            y = models[stage](inputs)

            # ---- 严格对齐：一次反向传播得到对 d 维输入的梯度 ----
            grad_X = tape.gradient(y, x)              # [P,d]
            if grad_X is None:
                grad_X = tf.zeros_like(x)
            SZ = tf.reduce_sum(grad_X, axis=1, keepdims=True)

            # 计算 y_next
            t_next = tf.constant(np.ones((num_points, 1)) * ((n + 1) * h), dtype=tf.float32)
            inputs_next = tf.concat([x_next, t_next], axis=1)

            if n < num_steps - 1:
                y_next = models[stage](inputs_next)
            else:
                y_next = tf.reduce_sum(tf.sin(x_next), axis=1, keepdims=True)

            # ---- 严格对齐：预计算 sin_sum 和 cos_sum ----
            sin_sum = tf.reduce_sum(tf.sin(x), axis=1, keepdims=True)
            cos_sum = tf.reduce_sum(tf.cos(x), axis=1, keepdims=True)
            sigma_val = a + b * sin_sum

            # ---- 严格对齐：计算自由项 f_base ----
            f_base = -b * sin_sum * cos_sum * tf.exp(-r * (T - t_val - stage * tau * I)) \
                     + tf.cos(sigma_val * SZ) - tf.cos(sigma_val * cos_sum * tf.exp(-r * (T - t_val - stage * tau * I)))

            # ---- 严格对齐：延迟项的处理 ----
            if stage < J:
                max_idx_next_stage = N - (stage + 1) * K - 1
                if n <= max_idx_next_stage:
                    inputs_delay = tf.concat([x, t_val + (stage + 1) * tau * I], axis=1)
                    delay_term = models[stage + 1](inputs_delay)
                else:
                    delay_term = tf.exp(-r * (T - t_val - (stage + 1) * tau * I)) * sin_sum

                # 修正：严格遵循 PDE 公式，只乘 -r * exp(-tau*r)，不需要乘 sin_sum
                f = f_base + 0.5 * sigma_val**2 * tf.exp(-tau * r) * tf.exp(-r * (T - t_val - (stage + 1) * tau * I)) * sin_sum \
                    - r * I * tf.exp(-tau * r) * delay_term
            else:
                delay_phi = tf.exp(-r * (T - t_val - (stage + 1) * tau * I)) * sin_sum
                f = f_base + (0.5 * sigma_val**2 - r * I) * tf.exp(-tau * r) * delay_phi

            # ---- 严格对齐：梯度与布朗增量点积 ----
            grad_w_sum = tf.reduce_sum(grad_X * sigma_val * w, axis=1, keepdims=True)

            # 计算残差并累加到总 Loss
            pde_loss = y - h * f + grad_w_sum - y_next
            loss_value += tf.reduce_mean(tf.square(pde_loss))

    del tape
    return loss_value

# ========== 分阶段训练函数 ==========
def train_stage(stage, X, all_w):
    print(f"Training Stage {stage}...")
    num_steps = N - stage * K

    # 设定该阶段的训练轮数
    if stage == J:
        Iteration = 4000
    else:
        Iteration = 4000

    # 每个阶段开始时，重置初始学习率
    optimizer.learning_rate.assign(0.0005)

    for iteration in range(Iteration):
        # 每隔 1000 轮学习率减半
        if iteration > 0 and iteration % 2000 == 0:
            current_lr = optimizer.learning_rate.numpy()
            new_lr = current_lr * 0.5
            optimizer.learning_rate.assign(new_lr)
            # 可选：打印一下学习率变化
            # print(f"    -> Learning rate decayed to {new_lr}")

        with tf.GradientTape() as tape:
            loss = compute_stage_loss(stage, X, all_w)

        grads = tape.gradient(loss, models[stage].trainable_variables)
        grads = [tf.clip_by_value(grad, -1, 1) for grad in grads]
        optimizer.apply_gradients(zip(grads, models[stage].trainable_variables))

        #if iteration % 50 == 0:
         #   print(f"  Stage {stage}, Iter {iteration}, Loss: {loss.numpy():.6f}, LR: {optimizer.learning_rate.numpy():.6f}")


# 参数训练过程
start_time = time.time()

# 预生成样本路径
x_init_np = np.random.normal(math.pi/2, sqrt_h * math.sqrt(2), (num_points, d))
x_init = tf.constant(x_init_np, dtype=tf.float32)

all_w = pregenerate_random_variables(N + 1, num_points, d)

# 前向生成Xt的样本路径（向量化，严格与 DBDP2-DS 一致）
X = [x_init]                                         # x_init: [P, d]
for k in range(N + 1):
    x = X[-1]                                        # [P, d]

    # 向量化预计算
    sin_sum = tf.reduce_sum(tf.sin(x), axis=-1, keepdims=True)   # [P, 1]
    sigma_val = a + b * sin_sum                                  # [P, 1]

    # 向量化更新 X
    x_next = x + (b * sin_sum) * h + sigma_val * all_w[k]          # [P, d]

    X.append(x_next)

# 从最深层J向表层0训练
for stage in range(J, -1, -1):
    start_idx = stage * K
    stage_X = X[start_idx:]
    stage_w = all_w[start_idx:]
    train_stage(stage, stage_X, stage_w)

end_time = time.time()
print(f"Training completed in {end_time - start_time:.2f} seconds")

# ========== 误差可视化, 绘图 ==========
def simulate_Y(T=1, N=100, d=1):
    t = np.linspace(0, T, N+1)
    X_true = np.ones((N+1, d)) * math.pi/2
    Y_pred = np.zeros(N+1)
    Y_true = np.zeros(N+1)

    for i in range(N+1):
        Y_true[i] = np.exp(-r * (T - i * h)) * sum(np.sin(X_true[i]))
        x_input = tf.constant(X_true[i].reshape(1, d), dtype=tf.float32)
        t_tensor = tf.reshape(tf.constant(i * h, dtype=tf.float32), (1,1))
        inputs_text = tf.concat([x_input, t_tensor], axis=1)

        # 使用第 0 阶段的网络预测整个轨迹
        Y_pred[i] = models[0](inputs_text).numpy()

        if i < N:
            w_val = np.sqrt(h) * np.random.normal(0, 1, d)
            X_true[i+1] = X_true[i] + b * h + (a + b * np.sin(X_true[i])) * w_val

    return t, X_true, Y_pred, Y_true

def simulate_u(T=1, n=0, a=0, b=math.pi, Nx=40, d=1):
    x = np.linspace(a, b, Nx+1)
    u_exact = np.zeros(Nx+1)
    u_pred = np.zeros(Nx+1)

    for i in range(Nx+1):
        u_exact[i] = math.exp(-r * (T - n * h)) * math.sin(x[i])
        x_test = tf.constant(x[i].reshape(1, d), dtype=tf.float32)
        t_tensor = tf.reshape(tf.constant(n * h, dtype=tf.float32), (1,1))
        inputs_text = tf.concat([x_test, t_tensor], axis=1)

        # 决定当前时刻属于哪个阶段
        stage_idx = min(int((T - n * h) // tau), J)
        # 注意：为了预测方便，统一使用 stage 0 的网络（它在表层应该学到了全局映射）
        u_pred[i] = models[0](inputs_text).numpy()

    return x, u_exact, u_pred


# 绘图代码：画出 10 次独立模拟的 Yt 过程对比
def plot_results_Yt(num_simulations=10):
    plt.figure(figsize=(12, 8))

    # 设置维度为 100 来测试高维情况
    d_test = 1

    for i in range(num_simulations):
        # 每次调用 simulate_Y 都会用新的随机布朗运动生成新的轨迹
        t, X_true, Y_pred, Y_true = simulate_Y(T=1, N=100, d=1)

        # 为了图例清晰，只在第一次画的时候加上 label
        if i == 0:
            plt.plot(t, Y_pred, 'r--', alpha=0.4, label='Predicted Y')
            plt.plot(t, Y_true, 'b-', alpha=0.6, label='True Y')
        else:
            plt.plot(t, Y_pred, 'r--', alpha=0.4)
            plt.plot(t, Y_true, 'b-', alpha=0.6)

    plt.xlabel('s (Time)', fontsize=14)
    plt.ylabel('Ys', fontsize=14)
    plt.title(f'Yt Process Comparison across {num_simulations} Simulations (d={d_test})', fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=12, loc='best')
    plt.tight_layout()
    plt.savefig('Yt_comparison_10_runs.png', dpi=300) # 保存图片
    plt.show()

# 执行绘图（画出 10 次）
plot_results_Yt(num_simulations=10)

def plot_results_u():
    x, u_exact_0, u_pred_0 = simulate_u(T=1, n=0, a=0, b=math.pi, Nx=40, d=1)
    x, u_exact_1, u_pred_1 = simulate_u(T=1, n=20, a=0, b=math.pi, Nx=40, d=1)
    x, u_exact_2, u_pred_2 = simulate_u(T=1, n=40, a=0, b=math.pi, Nx=40, d=1)
    x, u_exact_3, u_pred_3 = simulate_u(T=1, n=59, a=0, b=math.pi, Nx=40, d=1)

    plt.figure(figsize=(18, 12))
    plt.subplot(2, 2, 1)
    plt.plot(x, u_exact_0, 'b-', label='exact_u')
    plt.plot(x, u_pred_0, 'r--', label='pred_u')
    plt.ylabel('u(0.99,x)')
    plt.legend()

    plt.subplot(2, 2, 2)
    plt.plot(x, u_exact_1, 'b-', label='exact_u')
    plt.plot(x, u_pred_1, 'r--', label='pred_u')
    plt.ylabel('u(0.66,x)')
    plt.legend()

    plt.subplot(2, 2, 3)
    plt.plot(x, u_exact_2, 'b-', label='exact_u')
    plt.plot(x, u_pred_2, 'r--', label='pred_u')
    plt.ylabel('u(0.33,x)')
    plt.legend()

    plt.subplot(2, 2, 4)
    plt.plot(x, u_exact_3, 'b-', label='exact_u')
    plt.plot(x, u_pred_3, 'r--', label='pred_u')
    plt.ylabel('u(0.01,x)')
    plt.legend()

    plt.tight_layout()
    plt.savefig('img_fbsnn_dbldp.png', dpi=300)
    plt.show()

plot_results_u()