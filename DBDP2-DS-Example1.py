import tensorflow as tf
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # 使用CPU
import numpy as np
import matplotlib.pyplot as plt
import math
import time
import statistics
from tensorflow.keras.layers import Layer, Dense

# =====================================================================================
# Important Note on the Mesh-Refinement Convergence Study (Example 1):
#
# To strictly isolate and verify the theoretical convergence rate without
# interference from other numerical errors, the term `(sigma^2 / 2) * u` in the source term f(t,x,u,u_x,u(t-0.5,x))
# is intentionally computed using the EXACT analytical solution in this specific script.
#
# This eliminates network learning variance for this linear term, allowing the true
# discretization error slope to be clearly observed.
#
# Note: The essential delay term `u(t-tau, x)` still strictly uses the numerical
# approximation from the fully trained network at stage j=1 (training order in this example: j = 1, 0)
# to preserve the delayed nature of the DPDE.

# This source term substitution is ONLY for the convergence test, NOT for the
# general accuracy evaluations for Y_0 in the main results.
# =====================================================================================

# 设置随机种子以确保可重复性, 求均值，标准差时注释掉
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
r = 1; mu = 0.5; theta = 1; T = 1; d = 1; tau = 1/2
N = 80; h = T/N

# 预分配内存和预计算常量
num_points = 1000
T_const = tf.constant(np.ones((num_points, 1)), dtype=tf.float32) * T
I = tf.constant(np.ones((num_points, 1)), dtype=tf.float32)

# 预计算一些常量
sqrt_h = math.sqrt(h)
theta_sqrt_d = theta / math.sqrt(d)

# 创建神经网络族
models_Y0 = [PINNFeedForward(input_dim=d, hidden_dim=d+20, output_dim=1) for _ in range(N)]
models_Y1 = [PINNFeedForward(input_dim=d, hidden_dim=d+20, output_dim=1) for _ in range(int(N/2))]
#########################################################################################################
# 预分配内存用于存储变量
x_init = [tf.ones((num_points, 1), dtype=tf.float32) * math.pi/2 for _ in range(d)]

# 定义批量生成随机数的函数
def pregenerate_random_variables(N, num_points, d):
    # 预生成所有时间步,所有样本路径对应的布朗运动增量
    all_w = np.random.normal(0, 1, (N, num_points, d)) * sqrt_h

    # 转换为TensorFlow常量
    all_w = tf.constant(all_w, dtype=tf.float32)

    return all_w

#######################################################################################################
# 定义单步训练函数，训练网络Y
def train_step0(n, x, x_next, w, t_val):
    with tf.GradientTape(persistent=True) as tape:
        # 监控变量
        variables = x.copy()
        for var in variables:
            tape.watch(var)

        # 准备输入当前时间节点上的输入
        inputs = tf.concat(x, axis=1)
        y0 = models_Y0[n](inputs)

        # 计算解关于x的梯度
        gradients0 = [tape.gradient(y0, var) for var in variables]

        # 准备下一时间节点的输入
        inputs_next = tf.concat(x_next, axis=1)

        if n < N-1:
            y_next0 = models_Y0[n+1](inputs_next)
        else:
            y_next0 = sum(tf.sin(x_i) for x_i in x_next)

        # Compute source term f0
        #
        # Option 1: Substitute u with the exact solution e^{-t}sin(x)
        # (Used ONLY in the mesh-refinement convergence study to
        # isolate time-discretization errors from network errors)

        #f0 = 0.5 * theta ** 2/d *  tf.exp(-r * (T_const - t_val)) * sum(tf.sin(x_i) for x_i in x)\
         #   - mu * tf.exp(-r * (T_const - t_val)) * sum(tf.cos(x_i) for x_i in x)

        # Option 2: Keep u as the network's prediction (y0) for general evaluations
        # (This is the standard formulation used for general accuracy tests)
        # -------------------------------------------------------------
        f0 = 0.5 * theta ** 2/d *  y0\
            - mu * tf.exp(-r * (T_const - t_val)) * sum(tf.cos(x_i) for x_i in x)

        if n < N/2:
            f0 = f0 - r * tf.reshape(models_Y1[n](inputs), [num_points, 1]) * math.exp(-1/2)
        else:
            f0 = f0 - r * tf.exp(-r * (T_const - t_val - tau * I)) * sum(tf.sin(x_i) for x_i in x) * math.exp(-tau)

        # 计算BSDE的残差
        grad_w_sum0 = tf.constant(0.0, dtype=tf.float32)
        for i in range(d):
            grad_w_sum0 += gradients0[i] * theta_sqrt_d * w[:, i:i+1]

        pde_loss0 = y0 - h * f0 + grad_w_sum0 - y_next0

        #将损失函数定义为残差平方的期望
        loss_value0 = tf.reduce_mean(tf.square(pde_loss0))

    # 应用随机梯度下降更新一次神经网络Y的参数
    grads0 = tape.gradient(loss_value0, models_Y0[n].trainable_variables)
    grads0 = [tf.clip_by_value(grad, -1, 1) for grad in grads0]
    optimizer.apply_gradients(zip(grads0, models_Y0[n].trainable_variables))

    del tape
    return loss_value0

#######################################################################################################
# 定义单步训练函数，训练网络Y1
def train_step1(n, x, x_next, w, t_val):
    with tf.GradientTape(persistent=True) as tape:
        # 监控变量
        variables = x.copy()
        for var in variables:
            tape.watch(var)

        # 准备输入当前时间节点上的输入
        inputs = tf.concat(x, axis=1)
        y1 = models_Y1[n](inputs)

        # 计算解关于x的梯度
        gradients1 = [tape.gradient(y1, var) for var in variables]

        # 准备下一时间节点的输入
        inputs_next = tf.concat(x_next, axis=1)

        if n < int(N/2)-1:
            y1_next = models_Y1[n+1](inputs_next)
        else:
            y1_next = sum(tf.sin(x_i) for x_i in x_next)

        # -------------------------------------------------------------
        # Compute free term f1 (for the delayed term)
        #
        # Option 1: Substitute y1 with the exact solution
        # (Note: Used ONLY in the mesh-refinement convergence study to
        # isolate temporal discretization errors from network errors)
        #f1 = 0.5 * theta ** 2/d * tf.exp(-r * (T_const - t_val - 1/2 * I)) * sum(tf.sin(x_i) for x_i in x) \
         #   - mu * tf.exp(-r * (T_const - t_val - tau * I)) * sum(tf.cos(x_i) for x_i in x) \
         #   - r * tf.exp(-r * (T_const - t_val - 2 * 1/2 * I)) * sum(tf.sin(x_i) for x_i in x) * math.exp(-1/2)

        # Option 2: Keep y1 as the network's prediction from the previous stage
        # (Standard formulation for general accuracy evaluations)
        f1 = 0.5 * theta ** 2/d * y1 \
            - mu * tf.exp(-r * (T_const - t_val - tau * I)) * sum(tf.cos(x_i) for x_i in x) \
            - r * tf.exp(-r * (T_const - t_val - 2 * 1/2 * I)) * sum(tf.sin(x_i) for x_i in x) * math.exp(-1/2)

        # 计算BSDE的残差
        grad_w_sum1 = tf.constant(0.0, dtype=tf.float32)
        for i in range(d):
            grad_w_sum1 += gradients1[i] * theta_sqrt_d * w[:, i:i+1]

        pde_loss1 = y1 - h * f1 + grad_w_sum1 - y1_next

        #将损失函数定义为残差平方的期望
        loss_value1 = tf.reduce_mean(tf.square(pde_loss1))

    # 应用随机梯度下降更新一次神经网络V的参数
    grads1 = tape.gradient(loss_value1, models_Y1[n].trainable_variables)
    grads1 = [tf.clip_by_value(grad, -1, 1) for grad in grads1]
    optimizer.apply_gradients(zip(grads1, models_Y1[n].trainable_variables))

    del tape
    return loss_value1

#######################################################################################################
#参数训练过程
start_time = time.time()
loss_history = []
relative_L1_error_history = []

epochs = 1
for epoch in range(epochs):

    # 预生成所有随机数，即布朗运动增量
    all_w = pregenerate_random_variables(N+1, num_points, d)

    # 前向生成Xt的样本路径
    X = [x_init]
    for k in range(N+1):
        x = X[-1]

        x_next = []
        for i in range(d):
            x_next.append(x[i] + mu * h * I + theta_sqrt_d * all_w[k, :, i:i+1])

        X.append(x_next)


    #Y1的反向训练过程
    for l in range(int(N/2)-1, -1, -1):
        dummy_tensor_1 = tf.ones((1, d), dtype=tf.float32)
        output_tensor1 = models_Y1[l](dummy_tensor_1)

        if l < int(N/2)-1:
            Iteration = 300
            models_Y1[l].set_weights(models_Y1[l+1].get_weights())
            optimizer.learning_rate.assign(0.0005)
        else:
            Iteration = 4500
            optimizer.learning_rate.assign(0.0005)

        t_val = tf.constant(np.ones((num_points, 1)) * (l * h), dtype=tf.float32)

        for iteration in range(Iteration):

            if l < int(N/2)-1:
                # 每隔100轮学习率减半
                if iteration > 0 and iteration % 100 == 0:
                    current_lr = optimizer.learning_rate.numpy()
                    new_lr = current_lr * 0.5
                    optimizer.learning_rate.assign(new_lr)
            else:
                # 每隔1500轮学习率减半
                if iteration > 0 and iteration % 1500 == 0:
                    current_lr = optimizer.learning_rate.numpy()
                    new_lr = current_lr * 0.5
                    optimizer.learning_rate.assign(new_lr)


            #准备单步训练函数的输入
            x = X[l]
            x_next = X[l+1]
            w = all_w[l]

            #调用单步训练函数更新参数
            loss_value1 = train_step1(l, x, x_next, w, t_val)


    # Y0的反向训练过程
    for n in range(N-1, -1, -1):

        dummy_tensor_0 = tf.ones((1, d), dtype=tf.float32)
        output_tensor0 = models_Y0[n](dummy_tensor_0)

        if n < N-1:
            Iteration = 300
            models_Y0[n].set_weights(models_Y0[n+1].get_weights())
            optimizer.learning_rate.assign(0.0005)
        else:
            Iteration = 4500
            optimizer.learning_rate.assign(0.0005)

        t_val = tf.constant(np.ones((num_points, 1)) * (n * h), dtype=tf.float32)

        for iteration in range(Iteration):

            if n < N-1:
                # 每隔100轮学习率减半
                if iteration > 0 and iteration % 100 == 0:
                    current_lr = optimizer.learning_rate.numpy()
                    new_lr = current_lr * 0.5
                    optimizer.learning_rate.assign(new_lr)
            else:
                # 每隔1000轮学习率减半
                if iteration > 0 and iteration % 1500 == 0:
                    current_lr = optimizer.learning_rate.numpy()
                    new_lr = current_lr * 0.5
                    optimizer.learning_rate.assign(new_lr)


            #准备单步训练函数的输入
            x = X[n]
            x_next = X[n+1]
            w = all_w[n]

            #调用单步训练函数更新参数
            loss_value = train_step0(n, x, x_next, w, t_val)


end_time = time.time()
elapsed_time = end_time - start_time
print(f"Training completed in {elapsed_time:.2f} seconds")
#########################################################################################################


#######################################################################################################
# ========== 严格按照正向 SDE 采样生成测试集 ==========
def generate_test_paths(T=1, N=80, d=1, num_test_paths=10000):
    """
    根据正向 SDE: X_{s_{i+1}} = X_{s_i} + mu*h + theta*sqrt(h)/sqrt(d)*W 生成轨迹
    注意：这里的 time 是正向时间。
    """
    h = T / N
    sqrt_h = math.sqrt(h)
    theta_sqrt_d = theta / math.sqrt(d)

    # 初始点 x_0 (根据你的算例设定)
    X_0 = np.ones((num_test_paths, d)) * (math.pi / 2) # 或者你的 x_init

    # 预分配存储所有时间步的 X 轨迹
    X_paths = np.zeros((N + 1, num_test_paths, d))
    X_paths[0] = X_0

    # 用 numpy 一次性生成所有随机增量 (不受 TensorFlow seed 影响)
    np.random.seed(123) # 固定测试集种子，保证评估的公平性
    dW = np.random.normal(0, 1, (N, num_test_paths, d)) * sqrt_h

    for i in range(N):
        # 对应正向时间 t_i
        X_paths[i+1] = X_paths[i] + mu * h + theta_sqrt_d * dW[i]

    return X_paths # 形状 [N+1, num_test_paths, d]

# ========== 计算所有时间节点上 Y 的最大均方误差 (Max MSE) ==========
def calculate_max_MSE_Y(X_paths, T=1, N=80):
    print("Calculating Max MSE (L2) Error for Y across all time nodes...")
    h = T / N
    max_mse_error = 0.0
    max_error_node = 0

    # 遍历时间节点 n = 0  到 N-1
    for n in range(N):
        # 1. 获取当前反向节点对应的正向时间和 SDE 样本
        # 反向时间 s_n = n*h, 对应正向时间 t = T - n*h
        t_forward = T - n * h

        # 【核心修正】直接从正向 SDE 轨迹中取出当前时刻的 X 样本
        # 正向轨迹对应索引 n
        X_t = X_paths[n]
        x_tensor = tf.constant(X_t, dtype=tf.float32)

        # 2. 计算真解 Y_exact = exp(-r*t) * sum(sin(x_i))
        exact_factor = math.exp(- t_forward)
        Y_exact = exact_factor * np.sum(np.sin(X_t), axis=1, keepdims=True)

        # 3. 计算网络预测
        Y_pred = models_Y0[n](x_tensor).numpy()

        # 4. 计算当前节点的 MSE
        mse_n = np.mean(np.square(Y_pred - Y_exact))

        if mse_n > max_mse_error:
            max_mse_error = mse_n
            max_error_node = n

    print(f"Max MSE Error for Y is: {max_mse_error:.6e} (at node n={max_error_node})")
    return max_mse_error


# ========== 计算 Z 的期望 L2 误差 ==========
def calculate_Z_error(X_paths, T=1, N=80):
    print("Calculating Z error...")
    h = T / N
    Z_error_sum = 0.0

    for n in range(N):
        t_forward = T - n * h

        # 【核心修正】获取正向 SDE 的 X 样本
        X_t = X_paths[n]
        x_tensor = tf.constant(X_t, dtype=tf.float32)

        # 1. 真解梯度 Z_exact = exp(-r*t) * cos(x_i) * sigma
        exact_factor = math.exp(- t_forward)
        Z_exact = exact_factor * np.cos(X_t) * (theta / math.sqrt(d))

        # 2. 网络预测的梯度
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(x_tensor)
            u_pred = models_Y0[n](x_tensor)
            Z_pred = tape.gradient(u_pred, x_tensor)
            Z_pred_scaled = Z_pred * (theta / math.sqrt(d))
        del tape

        # 3. 累加 MSE * h (时间积分)
        mse_n = tf.reduce_mean(tf.square(Z_exact - Z_pred_scaled)).numpy()
        Z_error_sum += mse_n * h

    print(f"Expected L2 Error for Z: {Z_error_sum:.6f}")
    return Z_error_sum

# ========== 主程序调用 ==========
# 1. 生成正向 SDE 测试轨迹
X_test_paths = generate_test_paths(T=1, N=N, d=d, num_test_paths=10000)

# 2. 计算误差
max_mse_Y = calculate_max_MSE_Y(X_test_paths, T=1, N=N)
z_error = calculate_Z_error(X_test_paths, T=1, N=N)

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
        Y_true[i] = np.exp(- (T - i * h)) * np.sum(np.sin(X_true[i]))

        # 计算预测值
        x_input = tf.constant(X_true[i].reshape(1, d), dtype=tf.float32)
        Y_pred[i] = models_Y0[min(i, N-1)](x_input).numpy()

        if i < N:
            # 更新X
            w_val = np.sqrt(h) * np.random.normal(0, 1, d)
            X_true[i+1] = X_true[i] + (mu) * h + (theta) * w_val

    return t, X_true, Y_pred, Y_true


def simulate_u(T=1, n=0, a=0.6, b=1.4, Nx=40, d=1, num_simulations=1):

    x = np.linspace(a, b, Nx+1)
    u_exact = np.zeros(Nx+1)
    u_pred = np.zeros(Nx+1)
    partial_x_u_exact = np.zeros(Nx+1)
    partial_x_u_pred = np.zeros(Nx+1)

    for i in range(Nx+1):
        u_exact[i] = math.exp(- (T - n * h)) * math.sin(x[i])
        partial_x_u_exact[i] = math.exp(- (T - n * h)) * math.cos(x[i])
        x_test = tf.constant(x[i].reshape(1, d), dtype=tf.float32)

        with tf.GradientTape(persistent=True) as tape:
            tape.watch(x_test)
            u_pred_tf = models_Y0[n](x_test)
            u_pred[i] = u_pred_tf.numpy()
            partial_x_u_pred[i] = tape.gradient(u_pred_tf, x_test).numpy()

        del tape

    return x, u_exact, u_pred, partial_x_u_exact, partial_x_u_pred

#####################################################################################################
# 绘图函数,Yt
def plot_results_Yt(num_simulations=1):
    plt.figure(figsize=(12, 8))

    for i in range(num_simulations):
        t, X_true, Y_pred, Y_true = simulate_Y(T=1, theta=1, N=N, d=1, num_simulations=1)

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
        = simulate_u(T=1, n=1, a=0, b=math.pi, Nx=40, d=1, num_simulations=1)

    x, u_exact_1, u_pred_1, partial_x_u_exact_1, partial_x_u_pred_1 \
        = simulate_u(T=1, n=30, a=0, b=math.pi, Nx=40, d=1, num_simulations=1)

    x, u_exact_2, u_pred_2, partial_x_u_exact_2, partial_x_u_pred_2 \
        = simulate_u(T=1, n=60, a=0, b=math.pi, Nx=40, d=1, num_simulations=1)

    x, u_exact_3, u_pred_3, partial_x_u_exact_3, partial_x_u_pred_3 \
        = simulate_u(T=1, n=79, a=0, b=math.pi, Nx=40, d=1, num_simulations=1)

    # 创建图形
    plt.figure(figsize=(18, 12))  # 增加高度以更好地显示图例

    # 第一个子图
    plt.subplot(2, 2, 1)
    l1, = plt.plot(x, u_exact_0, 'b-', alpha=0.7, label='exact_u')
    l2, = plt.plot(x, u_pred_0, 'r--', alpha=0.7, label='pred_u')
    plt.xlabel('x', fontsize=15)
    plt.ylabel('u(0.99,x)', fontsize=12)
    plt.legend(loc='best', fontsize=12)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    # 第二个子图
    plt.subplot(2, 2, 2)
    l3, = plt.plot(x, u_exact_1, 'b-', alpha=0.7, label='exact_u')
    l4, = plt.plot(x, u_pred_1, 'r--', alpha=0.7, label='pred_u')
    plt.xlabel('x', fontsize=15)
    plt.ylabel('u(0.66,x)', fontsize=12)
    plt.legend(loc='best', fontsize=12)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    # 第三个子图
    plt.subplot(2, 2, 3)
    l3, = plt.plot(x, u_exact_2, 'b-', alpha=0.7, label='exact_u')
    l4, = plt.plot(x, u_pred_2, 'r--', alpha=0.7, label='pred_u')
    plt.xlabel('x', fontsize=15)
    plt.ylabel('u(0.33,x)', fontsize=12)
    plt.legend(loc='best', fontsize=12)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    # 第四个子图
    plt.subplot(2, 2, 4)
    l3, = plt.plot(x, u_exact_3, 'b-', alpha=0.7, label='exact_u')
    l4, = plt.plot(x, u_pred_3, 'r--', alpha=0.7, label='pred_u')
    plt.xlabel('x', fontsize=15)
    plt.ylabel('u(0.01,x)', fontsize=12)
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

mean = statistics.mean(data)
# 样本标准差（除以 n-1）
std_sample = statistics.stdev(data)
# 总体标准差（除以 n）
std_pop = statistics.pstdev(data)