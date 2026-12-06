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

class SingleHiddenLayerNetwork(Layer):
    def __init__(self, hidden_dim):
        super(SingleHiddenLayerNetwork, self).__init__()
        self.hidden_dim = hidden_dim
        self.linear = Dense(hidden_dim, activation='tanh')

    def call(self, inputs):
        return self.linear(inputs)

class PINNFeedForward(tf.keras.Model):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(PINNFeedForward, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # 单隐藏层结构
        self.hidden_layer = Dense(hidden_dim, activation='tanh')
        self.output_layer = Dense(output_dim)

    def call(self, inputs):
        x = self.hidden_layer(inputs)
        return self.output_layer(x)

#设置神经网络的结构和激活函数
###################################################################################################

# 使用Adam优化器
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)

# 定义PIDE的参数
r = 0.05; theta = 0.7; T = 1; N = 100; h = T/N; d = 5; tau=0.5  # 注：这里tau改成了0.3以产生J=3层，方便测试非整数逻辑

# ========== 关键改动：自动计算阶段数和每层步数 ==========
K = int(tau / h)  # 每个延迟窗口包含的时间步数 (如果是非整数 T/tau，K 依然是整数步)
J = int(T / tau)  # 阶段数 = int(T/tau) (自动处理非整数)
# =======================================================

# 预分配内存和预计算常量
num_points = 1000
T_const = tf.constant(np.ones((num_points, 1)), dtype=tf.float32) * T
I = tf.constant(np.ones((num_points, 1)), dtype=tf.float32)

# 预计算一些常量
sqrt_h = math.sqrt(h)

# ========== 关键改动：动态创建神经网络族 ==========
# 取消固定的 models_Y 和 models_Y1，改为 models[j][n] 二维列表
# models[j][n] 表示第 j 阶段、第 n 个时间步的网络
models = []
for j in range(J + 1):
    num_steps = N - j * K
    stage_models = [PINNFeedForward(input_dim=d, hidden_dim=d+20, output_dim=1)
                    for _ in range(num_steps)]
    models.append(stage_models)
# =================================================

# 预分配内存用于存储变量
# 初始点改为 [P, d] 张量（不再是 d 个 [P,1] 的列表）
x_init = tf.ones((num_points, d), dtype=tf.float32) * (math.pi / 2)

# 定义批量生成随机数的函数
def pregenerate_random_variables(N, num_points, d):
    # 预生成所有时间步,所有样本路径对应的布朗运动增量
    all_w = np.random.normal(0, 1, (N, num_points, d)) * sqrt_h
    # 转换为TensorFlow常量
    all_w = tf.constant(all_w, dtype=tf.float32)
    return all_w

#######################################################################################################
# ========== 关键改动：通用的单步训练函数 ==========
def train_step_general(stage, n, X, X_next, w, t_val):
    """
    通用单步训练函数，替代原版的 train_step 和 train_step1
    stage: 当前阶段 j (0 到 J-1)
    n: 当前阶段内的时间步索引 (0 到 N - stage*K - 1)
    """
    model = models[stage][n]
    P = tf.shape(X)[0]

    with tf.GradientTape(persistent=True) as tape:
        tape.watch(X)
        y = model(X)                        # [P,1]

        # ---- 一次反向传播得到对 d 维输入的梯度 ----
        grad_X = tape.gradient(y, X)              # [P,d]
        if grad_X is None:
            grad_X = tf.zeros_like(X)
        SZ = tf.reduce_sum(grad_X, axis=1, keepdims=True)   # 备用（本模型未用到）

        # 下一时间节点
        if n < len(models[stage]) - 1:
            y_next = models[stage][n + 1](X_next)
        else:
            # 终端条件
            y_next = math.exp(r * T) * tf.reduce_sum(tf.sin(X_next), axis=1, keepdims=True) / d

        # 预计算 sin , cos 之和，形状 [P,1]
        sum_sin = tf.reduce_sum(tf.sin(X), axis=1, keepdims=True)
        sum_cos = tf.reduce_sum(tf.cos(X), axis=1, keepdims=True)

        # ========== 通用化的延迟项逻辑 ==========
        if stage < J:  # 不是最深层
            # 下一阶段的最大有效索引
            max_idx_next_stage = N - (stage + 1) * K - 1
            if n <= max_idx_next_stage:
                delay_term = tf.reshape(models[stage + 1][n](X), [P, 1])
            else:
                # 超出下一阶段网络范围，由 phi 给出
                delay_term = math.exp(r * T) * tf.exp(r * (T_const - (T_const - t_val - (stage + 1) * tau * I))) * sum_sin / d

            f = (-r * y
                 + (2 * I + tf.cos(delay_term)) /
                   (2 * I + tf.cos(tf.exp(r * (T_const - (T_const - t_val - (stage + 1) * tau * I))) * sum_sin / d)) - I
                 #+ (2 * I + tf.sin(SZ)) / (2 * I + tf.sin(tf.exp(r * (T_const - (T_const - t_val))) * sum_cos/d )) - I
                 + 0.5 * theta ** 2 * math.exp(-r * tau) * delay_term)
        else:  # 最深层 stage == J-1，延迟项完全由 phi 给出
            delay_phi = tf.exp(r * (T_const - (T_const - t_val - (stage + 1) * tau * I))) * sum_sin / d
            #f = (-r * y + (2 * I + tf.sin(SZ)) / (2 * I + tf.sin(tf.exp(r * (T_const - (T_const - t_val))) * sum_cos / d )) - I
             #    + 0.5 * theta ** 2 * math.exp(-r * tau) * delay_phi)
            f = (-r * y + 0.5 * theta ** 2 * math.exp(-r * tau) * delay_phi)
        # =======================================

        # ---- 梯度与布朗增量点积，一次完成 ----
        grad_w_sum = tf.reduce_sum(grad_X * theta * w, axis=1, keepdims=True)  # [P,1]

        # 计算BSDE的残差
        pde_loss = y - h * f + grad_w_sum - y_next

        #将损失函数定义为残差平方的期望
        loss_value = tf.reduce_mean(tf.square(pde_loss))

    # 应用随机梯度下降更新一次神经网络的参数
    grads = tape.gradient(loss_value, model.trainable_variables)
    grads = [tf.clip_by_value(grad, -1, 1) for grad in grads]
    optimizer.apply_gradients(zip(grads, model.trainable_variables))

    del tape
    return loss_value
# =================================================

#############################################################################################################
# ========== 关键改动：通用的阶段训练函数 ==========
def train_stage(stage, X, all_w):
    """
    训练单个阶段的神经网络
    """
    num_steps = len(models[stage])  # 该阶段的时间步数

    for n in range(num_steps - 1, -1, -1):
        dummy_tensor = tf.ones((1, d), dtype=tf.float32)
        _ = models[stage][n](dummy_tensor)

        if n < num_steps - 1:
            Iteration = 300
            models[stage][n].set_weights(models[stage][n + 1].get_weights())
            optimizer.learning_rate.assign(0.0005)
        else:
            Iteration = 4500
            optimizer.learning_rate.assign(0.0005)

        t_val = tf.constant(np.ones((num_points, 1)) * (n * h), dtype=tf.float32)

        for iteration in range(Iteration):
            if n < num_steps - 1:
                if iteration > 0 and iteration % 100 == 0:
                    current_lr = optimizer.learning_rate.numpy()
                    optimizer.learning_rate.assign(current_lr * 0.5)
            else:
                if iteration > 0 and iteration % 1500 == 0:
                    current_lr = optimizer.learning_rate.numpy()
                    optimizer.learning_rate.assign(current_lr * 0.5)

            x = X[n]
            x_next = X[n + 1]
            w = all_w[n]

            loss_value = train_step_general(stage, n, x, x_next, w, t_val)
# =================================================

#######################################################################################################
#参数训练过程
start_time = time.time()
loss_history = []
relative_L1_error_history = []

epochs = 1
for epoch in range(epochs):

    # 预生成所有随机数，即布朗运动增量，生成 N+1 步保证索引不越界
    all_w = pregenerate_random_variables(N + 1, num_points, d)

    # 前向生成Xt的样本路径（向量化）
    X = [x_init]
    for k in range(N + 1):
        x = X[-1]                                   # [P,d]
        x_next = x + theta * all_w[k]               # [P,d]
        X.append(x_next)
    # ========== 通用化的反向训练过程 ==========
    for stage in range(J, -1, -1):
        start_idx = stage * K
        stage_X = X[start_idx:]
        stage_w = all_w[start_idx:]
        train_stage(stage, stage_X, stage_w)
    # =================================================

end_time = time.time()
elapsed_time = end_time - start_time
print(f"Training completed in {elapsed_time:.2f} seconds")

#########################################################################################################
#保存和加载已训练完成的神经网络模型
model_dir = "saved_models_delay_50d_general"
os.makedirs(model_dir, exist_ok=True)

# 保存所有模型
for j in range(J+1):
    for i, model in enumerate(models[j]):
        model_path = os.path.join(model_dir, f"model_J{j}_Y_{i}")
        model.save(model_path)

# 加载所有模型
models = []
for j in range(J):
    stage_models = []
    num_steps = N - j * K
    for i in range(num_steps):
        model_path = os.path.join(model_dir, f"model_J{j}_Y_{i}")
        loaded_model = tf.keras.models.load_model(model_path)
        stage_models.append(loaded_model)
    models.append(stage_models)
print("All models loaded successfully.")

# 绘制损失曲线
plt.figure(figsize=(10, 6))
plt.plot(loss_history)
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(False)
plt.show()

#######################################################################################################
# 误差可视化,绘图
def simulate_Y(T=1, theta=1, N=30, d=10, num_simulations=1):
    t = np.linspace(0, T, N+1)
    h = T / N

    # 预分配内存
    X_true = np.ones((N+1, d)) * math.pi/2
    Y_pred = np.zeros(N+1)
    Y_true = np.zeros(N+1)

    for i in range(N+1):
        # 计算真实值
        Y_true[i] = np.exp(r * (T - (T - i * h))) * np.sum(np.sin(X_true[i])) / d

        # 计算预测值（注意取模型的第一阶段）
        x_input = tf.constant(X_true[i].reshape(1, d), dtype=tf.float32)
        Y_pred[i] = models[0][min(i, N-1)](x_input).numpy()

        if i < N:
            # 更新X
            w_val = np.sqrt(h) * np.random.normal(0, 1, d)
            X_true[i+1] = X_true[i] + theta * w_val

    return t, X_true, Y_pred, Y_true


def simulate_u(T=1, n=0, a=0.6, b=1.4, Nx=40, d=1, num_simulations=1):
    x = np.linspace(a, b, Nx+1)
    u_exact = np.zeros(Nx+1)
    u_pred = np.zeros(Nx+1)
    partial_x_u_exact = np.zeros(Nx+1)
    partial_x_u_pred = np.zeros(Nx+1)

    for i in range(Nx+1):
        u_exact[i] = math.exp(-r * (T - n * h)) * math.sin(x[i])
        partial_x_u_exact[i] = math.exp(-r * (T - n * h)) * math.cos(x[i])
        x_test = tf.constant(x[i].reshape(1, d), dtype=tf.float32)

        with tf.GradientTape(persistent=True) as tape:
            tape.watch(x_test)
            u_pred_tf = models[0][n](x_test) # 取第一阶段的网络
            u_pred[i] = u_pred_tf.numpy()
            partial_x_u_pred[i] = tape.gradient(u_pred_tf, x_test).numpy()

        del tape

    return x, u_exact, u_pred, partial_x_u_exact, partial_x_u_pred


# 绘图函数,Yt
def plot_results_Yt(num_simulations=1):
    plt.figure(figsize=(12, 8))

    for i in range(num_simulations):
        t, X_true, Y_pred, Y_true = simulate_Y(T=1, theta=0.7, N=100, d=5, num_simulations=1)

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