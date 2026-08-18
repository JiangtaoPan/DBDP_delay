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
r = 1; mu = 0.5; theta = 1; T = 1; N = 80; h = T/N; d = 1; tau = 1/2

# 预分配内存和预计算常量
num_points = 1000
T_const = tf.constant(np.ones((num_points, 1)), dtype=tf.float32) * T
I = tf.constant(np.ones((num_points, 1)), dtype=tf.float32)

# 预计算一些常量
sqrt_h = math.sqrt(h)
theta_sqrt_d = theta / math.sqrt(d)

# 创建神经网络族
models_Y = [PINNFeedForward(input_dim=d, hidden_dim=d+20, output_dim=1) for _ in range(N)]
models_V = [PINNFeedForward(input_dim=d, hidden_dim=d+20, output_dim=1) for _ in range(int(N/2))]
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
def train_step(n, x, x_next, w, t_val):
    with tf.GradientTape(persistent=True) as tape:
        # 监控变量
        variables = x.copy()
        for var in variables:
            tape.watch(var)

        # 准备输入当前时间节点上的输入
        inputs = tf.concat(x, axis=1)
        y = models_Y[n](inputs)

        # 计算解关于x的梯度
        gradients = [tape.gradient(y, var) for var in variables]

        # 准备下一时间节点的输入
        inputs_next = tf.concat(x_next, axis=1)

        if n < N-1:
            y_next = models_Y[n+1](inputs_next)
        else:
            y_next = sum(tf.sin(x_i) for x_i in x_next)

        # 计算自由项f
        f = 0.5 * theta ** 2/d * tf.exp(-r * (T_const - t_val)) * sum(tf.sin(x_i) for x_i in x)\
            - mu * tf.exp(-r * (T_const - t_val)) * sum(tf.cos(x_i) for x_i in x)

        if n < N/2:
            f = f - r * tf.reshape(models_V[n](inputs), [num_points, 1]) * math.exp(-1/2)
        else:
            f = f - r * tf.exp(-r * (T_const - t_val - tau * I)) * sum(tf.sin(x_i) for x_i in x) * math.exp(-tau)

        # 计算BSDE的残差
        grad_w_sum = tf.constant(0.0, dtype=tf.float32)
        for i in range(d):
            grad_w_sum += gradients[i] * theta_sqrt_d * w[:, i:i+1]

        pde_loss = y - h * f + grad_w_sum - y_next

        #将损失函数定义为残差平方的期望
        loss_value = tf.reduce_mean(tf.square(pde_loss))

    # 应用随机梯度下降更新一次神经网络Y的参数
    grads = tape.gradient(loss_value, models_Y[n].trainable_variables)
    grads = [tf.clip_by_value(grad, -1, 1) for grad in grads]
    optimizer.apply_gradients(zip(grads, models_Y[n].trainable_variables))

    del tape
    return loss_value

#######################################################################################################
# 定义单步训练函数，训练网络V
def train_step0(n, x, x_next, w, t_val):
    with tf.GradientTape(persistent=True) as tape:
        # 监控变量
        variables = x.copy()
        for var in variables:
            tape.watch(var)

        # 准备输入当前时间节点上的输入
        inputs = tf.concat(x, axis=1)
        v = models_V[n](inputs)

        # 计算解关于x的梯度
        gradients0 = [tape.gradient(v, var) for var in variables]

        # 准备下一时间节点的输入
        inputs_next = tf.concat(x_next, axis=1)

        if n < int(N/2)-1:
            v_next = models_V[n+1](inputs_next)
        else:
            v_next = sum(tf.sin(x_i) for x_i in x_next)

        # 计算自由项f0
        f0 = 0.5 * theta ** 2/d * tf.exp(-r * (T_const - t_val - 1/2 * I)) * sum(tf.sin(x_i) for x_i in x) \
            - mu * tf.exp(-r * (T_const - t_val - tau * I)) * sum(tf.cos(x_i) for x_i in x) \
            - r * tf.exp(-r * (T_const - t_val - 2 * 1/2 * I)) * sum(tf.sin(x_i) for x_i in x) * math.exp(-1/2)

        # 计算BSDE的残差
        grad_w_sum0 = tf.constant(0.0, dtype=tf.float32)
        for i in range(d):
            grad_w_sum0 += gradients0[i] * theta_sqrt_d * w[:, i:i+1]

        pde_loss0 = v - h * f0 + grad_w_sum0 - v_next

        #将损失函数定义为残差平方的期望
        loss_value0 = tf.reduce_mean(tf.square(pde_loss0))

    # 应用随机梯度下降更新一次神经网络V的参数
    grads0 = tape.gradient(loss_value0, models_V[n].trainable_variables)
    grads0 = [tf.clip_by_value(grad, -1, 1) for grad in grads0]
    optimizer.apply_gradients(zip(grads0, models_V[n].trainable_variables))

    del tape
    return loss_value0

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


    #V1的反向训练过程
    for l in range(int(N/2)-1, -1, -1):
        dummy_tensor_0 = tf.ones((1, d), dtype=tf.float32)
        output_tensor0 = models_V[l](dummy_tensor_0)

        if l < int(N/2)-1:
            Iteration = 450
            models_V[l].set_weights(models_V[l+1].get_weights())
            optimizer.learning_rate.assign(0.0005)
        else:
            Iteration = 12000
            optimizer.learning_rate.assign(0.0005)

        t_val = tf.constant(np.ones((num_points, 1)) * (l * h), dtype=tf.float32)

        for iteration in range(Iteration):

            if l < int(N/2)-1:
                # 每隔100轮学习率减半
                if iteration > 0 and iteration % 150 == 0:
                    current_lr = optimizer.learning_rate.numpy()
                    new_lr = current_lr * 0.5
                    optimizer.learning_rate.assign(new_lr)
            else:
                # 每隔1500轮学习率减半
                if iteration > 0 and iteration % 3000 == 0:
                    current_lr = optimizer.learning_rate.numpy()
                    new_lr = current_lr * 0.5
                    optimizer.learning_rate.assign(new_lr)


            #准备单步训练函数的输入
            x = X[l]
            x_next = X[l+1]
            w = all_w[l]

            #调用单步训练函数更新参数
            loss_value1 = train_step0(l, x, x_next, w, t_val)


    # Y的反向训练过程
    for n in range(N-1, -1, -1):

        dummy_tensor_1 = tf.ones((1, d), dtype=tf.float32)
        output_tensor1 = models_Y[n](dummy_tensor_1)

        if n < N-1:
            Iteration = 450
            models_Y[n].set_weights(models_Y[n+1].get_weights())
            optimizer.learning_rate.assign(0.0005)
        else:
            Iteration = 12000
            optimizer.learning_rate.assign(0.0005)

        t_val = tf.constant(np.ones((num_points, 1)) * (n * h), dtype=tf.float32)

        for iteration in range(Iteration):

            if n < N-1:
                # 每隔100轮学习率减半
                if iteration > 0 and iteration % 150 == 0:
                    current_lr = optimizer.learning_rate.numpy()
                    new_lr = current_lr * 0.5
                    optimizer.learning_rate.assign(new_lr)
            else:
                # 每隔1000轮学习率减半
                if iteration > 0 and iteration % 3000 == 0:
                    current_lr = optimizer.learning_rate.numpy()
                    new_lr = current_lr * 0.5
                    optimizer.learning_rate.assign(new_lr)


            #准备单步训练函数的输入
            x = X[n]
            x_next = X[n+1]
            w = all_w[n]

            #调用单步训练函数更新参数
            loss_value = train_step(n, x, x_next, w, t_val)


end_time = time.time()
elapsed_time = end_time - start_time
print(f"Training completed in {elapsed_time:.2f} seconds")
#########################################################################################################
#保存和加载已训练完成的神经网络模型
model_dir = "saved_models_delay"
os.makedirs(model_dir, exist_ok=True)

# 保存所有 Y 模型
for i, model in enumerate(models_Y):
    model_path = os.path.join(model_dir, f"model_Y_{i}")
    model.save(model_path)
    print(f"Saved model_Y_{i} to {model_path}")

# 加载所有 Y 模型
models_Y = []
for i in range(N):
    model_path = os.path.join(model_dir, f"model_Y_{i}")
    loaded_model = tf.keras.models.load_model(model_path)
    models_Y.append(loaded_model)
    print(f"Loaded model_Y_{i}")

# 绘制损失曲线
plt.figure(figsize=(10, 6))
plt.plot(loss_history)
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
#plt.yscale('log')
plt.grid(False)
plt.show()

# 绘制相对L1误差曲线
plt.figure(figsize=(10, 6))
error_array = np.array(relative_L1_error_history[0:4011])
plt.plot(error_array.squeeze())
plt.title('Relative L1 Error', fontsize=12)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Error', fontsize=12)
#plt.yscale('log')
plt.grid(False)
plt.show()

#######################################################################################################
# 误差可视化,绘图
def simulate_Y(T=1, theta=1, N=120, d=1, num_simulations=1):
    t = np.linspace(0, T, N+1)
    h = T / N

    # 预分配内存
    X_true = np.ones((N+1, d)) * math.pi/2
    Y_pred = np.zeros(N+1)
    Y_true = np.zeros(N+1)

    for i in range(N+1):
        # 计算真实值
        Y_true[i] = np.exp(-r * (T - i * h)) * np.sum(np.sin(X_true[i]))

        # 计算预测值
        x_input = tf.constant(X_true[i].reshape(1, d), dtype=tf.float32)
        Y_pred[i] = models_Y[min(i, N-1)](x_input).numpy()

        if i < N:
            # 更新X
            w_val = np.sqrt(h) * np.random.normal(0, 1, d)
            X_true[i+1] = X_true[i] + mu * h + theta/math.sqrt(d) * w_val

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
            u_pred_tf = models_Y[n](x_test)
            u_pred[i] = u_pred_tf.numpy()
            partial_x_u_pred[i] = tape.gradient(u_pred_tf, x_test).numpy()

        del tape

    return x, u_exact, u_pred, partial_x_u_exact, partial_x_u_pred

#####################################################################################################
# 绘图函数,Yt
def plot_results_Yt(num_simulations=1):
    plt.figure(figsize=(12, 8))

    for i in range(num_simulations):
        t, X_true, Y_pred, Y_true = simulate_Y(T=1, theta=1, N=80, d=1, num_simulations=1)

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