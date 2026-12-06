import tensorflow as tf
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # 使用CPU
import numpy as np
import matplotlib.pyplot as plt
import math
import time
from tensorflow.keras.layers import Layer, Dense

# 设置随机种子以确保可重复性
tf.random.set_seed(42)
np.random.seed(42)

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

        self.hidden_layer = Dense(hidden_dim, activation='tanh')
        self.output_layer = Dense(output_dim)

    def call(self, inputs):
        x = self.hidden_layer(inputs)
        return self.output_layer(x)

# 设置神经网络的结构和激活函数
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)

# 定义DPDE的参数
r = 0.5; a = 1; b = 0.5; T = 1; N = 100; h = T/N; d = 1

# ========== 关键改动：自动计算阶段数 ==========
tau = 0.22  # 延迟时间
K = int(tau / h)  # 每个延迟窗口包含的时间步数
J = int(T / tau)  # 阶段数 = int(T/tau)
# =============================================

# 预分配内存和预计算常量
num_points = 1000
T_const = tf.constant(np.ones((num_points, 1)), dtype=tf.float32) * T
I = tf.constant(np.ones((num_points, 1)), dtype=tf.float32)

# 预计算一些常量
sqrt_h = math.sqrt(h)
sqrt_tau = math.sqrt(tau)

# ========== 关键改动：动态创建神经网络族 ==========
# models[j][n] 表示第 j 阶段、第 n 个时间步的网络
# 阶段 j 的时间步数为 N - j*K
models = []
for j in range(J + 1):
    num_steps = N - j * K
    stage_models = [PINNFeedForward(input_dim=d, hidden_dim=d+20, output_dim=1)
                    for _ in range(num_steps)]
    models.append(stage_models)
# =================================================

def pregenerate_random_variables(N, num_points, d):
    all_w = np.random.normal(0, 1, (N, num_points, d)) * sqrt_h
    all_w = tf.constant(all_w, dtype=tf.float32)
    return all_w


# ========== 关键改动：通用单步训练函数 ==========
def train_step_general(stage, n, X, X_next, w, t_val):
    """
    通用的单步训练函数

    参数:
        stage: 当前阶段索引 j (0, 1, ..., J)
        n: 当前阶段内的时间步索引 (0, ..., N - stage*K - 1)
        x, x_next: 当前和下一个时间步的状态
        w: 布朗运动增量
        t_val: 当前时间值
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
        S_Grad = tf.reduce_sum(grad_X, axis=1, keepdims=True)

        # 终端条件或使用下一时间步的网络
        if n < len(models[stage]) - 1:
            y_next = models[stage][n + 1](X_next)
        else:
            # 终端条件: Y^{(stage)}_{T-stage*tau} = phi(0, X) = sum(sin(x_i))
            y_next = tf.reduce_sum(tf.sin(X_next), axis=1, keepdims=True)

        # 计算自由项 f
        sin_sum = tf.reduce_sum(tf.sin(X), axis=1, keepdims=True)
        cos_sum = tf.reduce_sum(tf.cos(X), axis=1, keepdims=True)
        sigma_val = a + b * sin_sum

        f_base = -b * sin_sum * cos_sum * tf.exp(-r * (T - t_val - stage * tau * I))\
                +tf.cos(sigma_val * S_Grad) - tf.cos(sigma_val * cos_sum * tf.exp(-r * (T - t_val - stage * tau * I)))

        # ========== 修正：延迟项的处理 ==========
        if stage < J:  # 不是最深层
            # 下一阶段的最大有效索引
            max_idx_next_stage = N - (stage + 1) * K - 1

            if n <= max_idx_next_stage:
                # 在下一阶段网络的范围内，使用网络输出
                delay_term = tf.reshape(models[stage + 1][n](X), [P, 1])
            else:
                # 超出下一阶段网络范围，由 phi 给出
                delay_term = tf.exp(-r * (T - t_val - (stage + 1) * tau * I)) * sin_sum

            f = f_base + 0.5 * sigma_val**2 * tf.exp(-tau * r) * tf.exp(-r * (T - t_val - (stage + 1) * tau * I)) * sin_sum\
                - r * I * tf.exp(-tau * r) * delay_term
        else:  # 最深层 stage == J，延迟项完全由 phi 给出
            delay_phi = tf.exp(-r * (T - t_val - (stage + 1) * tau * I)) * sin_sum
            f = f_base + (0.5 * sigma_val**2 - r * I) * tf.exp(-tau * r) * delay_phi
        # =======================================

        # 计算BSDE的残差
        # ---- 梯度与布朗增量点积，一次完成 ----
        grad_w_sum = tf.reduce_sum(grad_X * sigma_val * w, axis=1, keepdims=True)  # [P,1]

        pde_loss = y - h * f + grad_w_sum - y_next

        loss_value = tf.reduce_mean(tf.square(pde_loss))

    grads = tape.gradient(loss_value, model.trainable_variables)
    grads = [tf.clip_by_value(grad, -1, 1) for grad in grads]
    optimizer.apply_gradients(zip(grads, model.trainable_variables))

    del tape
    return loss_value
# =================================================


# ========== 关键改动：统一的倒向训练过程 ==========
def train_stage(stage, X, all_w):
    """
    训练单个阶段的神经网络

    参数:
        stage: 阶段索引 j (J, J-1, ..., 0)
        X: 预先生成的样本路径
        all_w: 预先生成的布朗运动增量
    """
    num_steps = len(models[stage])  # 该阶段的时间步数

    for n in range(num_steps - 1, -1, -1):
        dummy_tensor = tf.ones((1, d), dtype=tf.float32)
        _ = models[stage][n](dummy_tensor)

        # 训练迭代次数
        if n < num_steps - 1:
            Iteration = 450
            models[stage][n].set_weights(models[stage][n + 1].get_weights())
            optimizer.learning_rate.assign(0.0005)
        else:
            Iteration = 4500
            optimizer.learning_rate.assign(0.0005)

        t_val = tf.constant(np.ones((num_points, 1)) * (n * h), dtype=tf.float32)

        for iteration in range(Iteration):
            if n < num_steps - 1:
                if iteration > 0 and iteration % 150 == 0:
                    current_lr = optimizer.learning_rate.numpy()
                    optimizer.learning_rate.assign(current_lr * 0.5)
            else:
                if iteration > 0 and iteration % 1500 == 0:
                    current_lr = optimizer.learning_rate.numpy()
                    optimizer.learning_rate.assign(current_lr * 0.5)

            #准备单步训练函数的输入
            x = X[n]          # [P,d]
            x_next = X[n + 1]   # [P,d]
            w = all_w[n]      # [P,d]

            #调用单步训练函数更新参数
            loss_value = train_step_general(stage, n, x, x_next, w, t_val)
# =================================================

# 参数训练过程
start_time = time.time()

epochs = 1
for epoch in range(epochs):

    x_init_np = np.random.normal(math.pi/2, sqrt_h * math.sqrt(2), (num_points, d))
    x_init = tf.constant(x_init_np, dtype=tf.float32)

    all_w = pregenerate_random_variables(N + 1, num_points, d)

    # 前向生成Xt的样本路径（向量化）
    X = [x_init]                                         # x_init: [P, d]
    for k in range(N + 1):
        x = X[-1]                                        # [P, d]

        sin_sum = tf.reduce_sum(tf.sin(x), axis=-1, keepdims=True)   # [P, 1]
        sigma_val = a + b * sin_sum                                  # [P, 1]

        x_next = x + (b * sin_sum) * h + sigma_val * all_w[k]          # [P, d]

        X.append(x_next)

    # ========== 关键改动：从最深层 (J层) 到第0层依次训练 ==========
    for stage in range(J, -1, -1):
        # 提取该阶段对应的时间步
        # 阶段 j 使用时间步 [j*K, N] 的数据
        start_idx = stage * K
        stage_X = X[start_idx:]
        stage_w = all_w[start_idx:]

        train_stage(stage, stage_X, stage_w)
    # =================================================

end_time = time.time()
elapsed_time = end_time - start_time
print(f"Training completed in {elapsed_time:.2f} seconds")


# 误差可视化,绘图
def simulate_Y(T=1, theta=1, N=100, d=1, num_simulations=1):
    t = np.linspace(0, T, N+1)
    h = T / N

    # 预分配内存
    X_true = np.ones((N+1, d)) * math.pi/2
    Y_pred = np.zeros(N+1)
    Y_true = np.zeros(N+1)

    for i in range(N+1):
        # 计算真实值
        Y_true[i] = np.exp(- r * (T - i * h)) * np.sum(np.sin(X_true[i]))

        # 计算预测值
        x_input = tf.constant(X_true[i].reshape(1, d), dtype=tf.float32)
        Y_pred[i] = models[0][min(i, N-1)](x_input).numpy()

        if i < N:
            # 更新X
            w_val = np.sqrt(h) * np.random.normal(0, 1, d)
            X_true[i+1] = X_true[i] + (b * np.sin(X_true[i])) * h + (a + b * np.sin(X_true[i])) * w_val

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
            u_pred_tf = models[0][n](x_test)
            u_pred[i] = u_pred_tf.numpy()
            partial_x_u_pred[i] = tape.gradient(u_pred_tf, x_test).numpy()

        del tape

    return x, u_exact, u_pred, partial_x_u_exact, partial_x_u_pred

#####################################################################################################
# 绘图函数,Yt
def plot_results_Yt(num_simulations=1):
    plt.figure(figsize=(12, 8))

    for i in range(num_simulations):
        t, X_true, Y_pred, Y_true = simulate_Y(T=1, theta=1, N=100, d=1, num_simulations=1)

        if i == 0:
            plt.plot(t, Y_pred, 'r--', alpha=0.7, label='Predicted Y')
            plt.plot(t, Y_true, 'b-', alpha=0.7, label='True Y')
        else:
            plt.plot(t, Y_pred, 'r--', alpha=0.7)
            plt.plot(t, Y_true, 'b-', alpha=0.7)

    #plt.title('Yt Process Comparison')
    plt.xlabel('s')
    plt.ylabel('Ys')
    plt.grid(True)
    plt.legend()
    plt.show()

# 执行绘图
plot_results_Yt(num_simulations=10)

# 绘图函数,u(tn,x)
def plot_results_u(num_simulations=1):
    # 获取数据
    x, u_exact_0, u_pred_0, partial_x_u_exact_0, partial_x_u_pred_0 \
        = simulate_u(T=1, n=0, a=math.pi/4, b=math.pi * 3/4, Nx=40, d=1, num_simulations=1)

    x, u_exact_1, u_pred_1, partial_x_u_exact_1, partial_x_u_pred_1 \
        = simulate_u(T=1, n=24, a=math.pi/4, b=math.pi * 3/4, Nx=40, d=1, num_simulations=1)

    x, u_exact_2, u_pred_2, partial_x_u_exact_2, partial_x_u_pred_2 \
        = simulate_u(T=1, n=49, a=math.pi/4, b=math.pi * 3/4, Nx=40, d=1, num_simulations=1)

    x, u_exact_3, u_pred_3, partial_x_u_exact_3, partial_x_u_pred_3 \
        = simulate_u(T=1, n=74, a=math.pi/4, b=math.pi * 3/4, Nx=40, d=1, num_simulations=1)

    # 创建图形
    plt.figure(figsize=(18, 12))  # 增加高度以更好地显示图例

    # 第一个子图
    plt.subplot(2, 2, 1)
    #l1, = plt.plot(x, u_exact_0, 'b-', alpha=0.7, label='exact_u')
    #l2, = plt.plot(x, u_pred_0, 'r--', alpha=0.7, label='pred_u')
    l1, = plt.plot(x, partial_x_u_exact_0, 'b-', alpha=0.7, label='exact_U')
    l2, = plt.plot(x, partial_x_u_pred_0, 'r--', alpha=0.7, label='pred_U')
    plt.xlabel('x', fontsize=15)
    plt.ylabel('DxU(1,x)', fontsize=12)
    plt.legend(loc='best', fontsize=12)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    # 第二个子图
    plt.subplot(2, 2, 2)
    #l3, = plt.plot(x, u_exact_1, 'b-', alpha=0.7, label='exact_u')
    #l4, = plt.plot(x, u_pred_1, 'r--', alpha=0.7, label='pred_u')
    l3, = plt.plot(x, partial_x_u_exact_1, 'b-', alpha=0.7, label='exact_U')
    l4, = plt.plot(x, partial_x_u_pred_1, 'r--', alpha=0.7, label='pred_U')
    plt.xlabel('x', fontsize=15)
    plt.ylabel('DxU(0.75,x)', fontsize=12)
    plt.legend(loc='best', fontsize=12)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    # 第三个子图
    plt.subplot(2, 2, 3)
    #l5, = plt.plot(x, u_exact_2, 'b-', alpha=0.7, label='exact_u')
    #l6, = plt.plot(x, u_pred_2, 'r--', alpha=0.7, label='pred_u')
    l5, = plt.plot(x, partial_x_u_exact_2, 'b-', alpha=0.7, label='exact_U')
    l6, = plt.plot(x, partial_x_u_pred_2, 'r--', alpha=0.7, label='pred_U')
    plt.xlabel('x', fontsize=15)
    plt.ylabel('DxU(0.50,x)', fontsize=12)
    plt.legend(loc='best', fontsize=12)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    # 第四个子图
    plt.subplot(2, 2, 4)
    #l7, = plt.plot(x, u_exact_3, 'b-', alpha=0.7, label='exact_u')
    #l8, = plt.plot(x, u_pred_3, 'r--', alpha=0.7, label='pred_u')
    l7, = plt.plot(x, partial_x_u_exact_3, 'b-', alpha=0.7, label='exact_U')
    l8, = plt.plot(x, partial_x_u_pred_3, 'r--', alpha=0.7, label='pred_U')
    plt.xlabel('x', fontsize=15)
    plt.ylabel('DxU(0.25,x)', fontsize=12)
    plt.legend(loc='best', fontsize=12)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    # 调整布局
    plt.tight_layout()

    # 保存和显示图像
    plt.savefig('img.png', dpi=300, bbox_inches='tight')  # 添加文件扩展名和提高质量
    plt.show()

# 执行绘图
plot_results_u(num_simulations=1)