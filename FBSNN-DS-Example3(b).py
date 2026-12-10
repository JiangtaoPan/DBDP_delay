import tensorflow as tf
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # 使用CPU
import numpy as np
import matplotlib.pyplot as plt
import math
import time
from tensorflow.keras.layers import Layer, Dense

# 设置随机种子以确保可重复性, 在计算估计量的均值，标准差时注释掉
#tf.random.set_seed(42)
#np.random.seed(42)

class CustomMultiLayerNetwork(tf.keras.layers.Layer):
    def __init__(self, hidden_dims, output_dim=1, activation='tanh'):
        """
        自定义多层神经网络

        参数:
        hidden_dims: list[int] - 隐藏层的维度列表，例如 [50, 30, 20] 表示3个隐藏层
        output_dim: int - 输出层维度
        activation: str - 隐藏层激活函数
        """
        super(CustomMultiLayerNetwork, self).__init__()
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.activation = activation

        # 创建隐藏层
        self.hidden_layers = []
        for i, dim in enumerate(hidden_dims):
            self.hidden_layers.append(
                Dense(dim, activation=activation, name=f'hidden_layer_{i+1}')
            )

        # 输出层（无激活函数）
        self.output_layer = Dense(output_dim, activation=None, name='output_layer')

    def call(self, inputs):
        x = inputs
        # 通过所有隐藏层
        for layer in self.hidden_layers:
            x = layer(x)
        # 输出层（无激活）
        return self.output_layer(x)


class PINNMultiLayer(tf.keras.Model):
    def __init__(self, input_dim, hidden_dims, output_dim=1, activation='tanh'):
        """
        多层PINN模型

        参数:
        input_dim: int - 输入维度，例如：2 (x,t) 或 3 (x,y,t)
        hidden_dims: list[int] - 隐藏层的维度列表
        output_dim: int - 输出维度
        activation: str - 隐藏层激活函数
        """
        super(PINNMultiLayer, self).__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.activation = activation

        # 创建神经网络
        self.network = CustomMultiLayerNetwork(
            hidden_dims=hidden_dims,
            output_dim=output_dim,
            activation=activation
        )

    def call(self, inputs):
        """
        前向传播

        参数:
        inputs: 输入张量，形状为 (batch_size, input_dim)

        返回:
        输出张量，形状为 (batch_size, output_dim)
        """
        return self.network(inputs)

#设置神经网络的结构和激活函数
###################################################################################################

# 使用Adam优化器
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)

# 定义PIDE的参数
r = 0.25; theta = 0.7; T = 1; N = 50; h = T/N; d = 10; tau=0.3  # 注：这里tau改成了0.3以产生J=3层，方便测试非整数逻辑

# ========== 关键改动：自动计算阶段数和每层步数 ==========
K = int(tau / h)  # 每个延迟窗口包含的时间步数 (如果是非整数 T/tau，K 依然是整数步)
J = int(T / tau) # T/tau=2 整数
# =======================================================

# 预分配内存和预计算常量
num_points = 1000
T_const = tf.constant(np.ones((num_points, 1)), dtype=tf.float32) * T
I = tf.constant(np.ones((num_points, 1)), dtype=tf.float32)

# 预计算一些常量
sqrt_h = math.sqrt(h)

# ========== 动态创建多阶段时空网络 ==========
# models[j] 表示第 j 阶段 (j=0, 1, ..., J)
models = []
for j in range(J + 1):
    # 每个阶段使用一个处理 (x,t) 的单一网络
    model = PINNMultiLayer(input_dim=d + 1, hidden_dims=[d+20, d+20], output_dim=1, activation='tanh')
    models.append(model)

def pregenerate_random_variables(N, num_points, d):
    all_w = np.random.normal(0, 1, (N, num_points, d)) * sqrt_h
    return tf.constant(all_w, dtype=tf.float32)
# =================================================

#######################################################################################################
# ========== 关键改动：通用的单步训练函数 ==========
def compute_stage_loss(stage, X, all_w):
    """
    计算第 stage 阶段内所有时间步的 BSDE 残差总和
    代码风格严格对齐 DBDP2-DS 的 train_step_general
    """
    num_steps = N - stage * K
    loss_value = 0.0

    with tf.GradientTape(persistent=True) as tape1:
        for n in range(num_steps):
            # 获取当前阶段步 n 对应的时间序列
            t_val = tf.constant(np.ones((num_points, 1)) * (n * h), dtype=tf.float32)

            # 因为前面已改为向量化，x 已经是 [P, d] 矩阵
            x = X[n]             # [P, d]
            x_next = X[n + 1]    # [P, d]
            w = all_w[n]         # [P, d]

            # 记录梯度
            tape1.watch(x)

            # 拼接输入 (x, t)
            inputs = tf.concat([x, t_val], axis=1)
            y = models[stage](inputs)

            # ---- 严格对齐：一次反向传播得到对 d 维输入的梯度 ----
            grad_X = tape1.gradient(y, x)              # [P,d]
            if grad_X is None:
                grad_X = tf.zeros_like(x)
            S_Grad = tf.reduce_sum(grad_X, axis=1, keepdims=True)

            # 计算 y_next
            t_next = tf.constant(np.ones((num_points, 1)) * ((n + 1) * h), dtype=tf.float32)
            inputs_next = tf.concat([x_next, t_next], axis=1)
            y_next = models[stage](inputs_next)

            # ---- 严格对齐：预计算 sin_sum 和 cos_sum ----
            # 计算 sum(cos(x_i)cos(x_{i+1}) - sin(x_i)sin(x_{i+1}))
            # 由于是循环索引，我们用 roll 错位一位来实现 x_{i+1}
            cos_x = tf.cos(x)
            sin_x = tf.sin(x)
            cos_x_next = tf.roll(cos_x, shift=-1, axis=1)
            sin_x_next = tf.roll(sin_x, shift=-1, axis=1)

            term = cos_x * cos_x_next - sin_x * sin_x_next
            grad_sum_exact = tf.exp(r * (T - (T - t_val - stage * tau * I))) * tf.reduce_sum(term, axis=1, keepdims=True) /d

            delay_term_exact = tf.exp(r * (T - (T - t_val - (stage + 1) * tau * I))) \
                               * tf.reduce_sum(tf.sin(x) * tf.cos(tf.roll(x, shift=-1, axis=1)), axis=1, keepdims=True) / d

            if stage < J:

                max_idx_next_stage = N - (stage + 1) * K - 1
                if n <= max_idx_next_stage:
                    delay_term = models[stage + 1](inputs)
                else:
                    # 由 phi 给出
                    delay_term = delay_term_exact

                term1 = -r * y
                term2 = tf.sin(delay_term) * tf.cos(theta * S_Grad)
                term3 = - tf.sin(delay_term_exact) * tf.cos(theta * grad_sum_exact)
                term4 = theta ** 2 * math.exp(-r * tau) * delay_term
                f = term1 + term2 + term3 + term4
            else:
                term1 = -r * y
                term3 = tf.sin(delay_term_exact) * (tf.cos(theta * S_Grad) - tf.cos(theta * grad_sum_exact))
                term4 = theta **2 * math.exp(-r * tau) * delay_term_exact
                f = term1 + term3 + term4

            # ---- 严格对齐：梯度与布朗增量点积 ----
            grad_w_sum = tf.reduce_sum(grad_X * theta * w, axis=1, keepdims=True)

            # 计算残差并累加到总 Loss
            pde_loss = y - h * f + grad_w_sum - y_next
            loss_value += tf.reduce_mean(tf.square(pde_loss))

            if n == num_steps - 1:
                loss_value += tf.reduce_mean(tf.square(y_next \
                    - math.exp(r * T) * tf.reduce_sum(tf.sin(x) * tf.cos(tf.roll(x, shift=-1, axis=1)), axis=1, keepdims=True)/d))

    del tape1
    return loss_value

#############################################################################################################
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

        with tf.GradientTape() as tape:
            loss = compute_stage_loss(stage, X, all_w)

        grads = tape.gradient(loss, models[stage].trainable_variables)
        grads = [tf.clip_by_value(grad, -1, 1) for grad in grads]
        optimizer.apply_gradients(zip(grads, models[stage].trainable_variables))

##############################################################################################################
# 参数训练过程
start_time = time.time()

# 预生成样本路径
x_init_np = np.random.normal(math.pi/4, sqrt_h * math.sqrt(2), (num_points, d))
x_init = tf.constant(x_init_np, dtype=tf.float32)

all_w = pregenerate_random_variables(N + 1, num_points, d)

# 前向生成Xt的样本路径（向量化，严格与 DBDP2-DS 一致）
X = [x_init]                                         # x_init: [P, d]
for k in range(N + 1):
    x = X[-1]                                        # [P, d]
    # 向量化更新 X
    x_next = x + theta * all_w[k]          # [P, d]
    X.append(x_next)

# 从最深层J向表层0训练
for stage in range(J, -1, -1):
    start_idx = stage * K
    stage_X = X[start_idx:]
    stage_w = all_w[start_idx:]
    train_stage(stage, stage_X, stage_w)

end_time = time.time()
print(f"Training completed in {end_time - start_time:.2f} seconds")


#######################################################################################################
# 误差可视化,绘图
def simulate_Y(T=1, theta=1, N=50, d=10, num_simulations=1):
    t = np.linspace(0, T, N+1)
    h = T / N

    # 预分配内存
    X_true = np.ones((N+1, d)) * math.pi/4
    Y_pred = np.zeros(N+1)
    Y_true = np.zeros(N+1)

    for i in range(N+1):
        # 计算真实值
        X_np = X_true[i]
        true_val = np.sum(np.sin(X_np) * np.cos(np.roll(X_np, -1))) / d
        Y_true[i] = np.exp(r * (T - (T - i * h))) * true_val

        x_input = tf.constant(X_true[i].reshape(1, d), dtype=tf.float32)
        t_tensor = tf.reshape(tf.constant(i * h, dtype=tf.float32), (1,1))
        inputs_text = tf.concat([x_input, t_tensor], axis=1)

        # 使用第 0 阶段的网络预测整个轨迹
        Y_pred[i] = models[0](inputs_text).numpy()

        if i < N:
            # 更新X
            w_val = np.sqrt(h) * np.random.normal(0, 1, d)
            X_true[i+1] = X_true[i] + theta * w_val

    return t, X_true, Y_pred, Y_true


# 绘图函数,Yt
def plot_results_Yt(num_simulations=1):
    plt.figure(figsize=(12, 8))

    for i in range(num_simulations):
        t, X_true, Y_pred, Y_true = simulate_Y(T=1, theta=0.7, N=50, d=10, num_simulations=1)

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