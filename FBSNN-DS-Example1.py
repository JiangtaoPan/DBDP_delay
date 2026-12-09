import tensorflow as tf
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # 使用CPU
import numpy as np
import matplotlib.pyplot as plt
import math
import time
from tensorflow.keras.layers import Layer, Dense

# 设置随机种子以确保可重复性，必要时不固定随机种子，注释掉这两行
tf.random.set_seed(42)
np.random.seed(42)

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

# 创建一个神经网络,输入为(t,x),d+1维
model_Y = PINNMultiLayer(input_dim = d + 1, hidden_dims = [21, 21], output_dim = 1, activation = 'tanh')
model_Y1 = PINNMultiLayer(input_dim = d + 1, hidden_dims = [21, 21], output_dim = 1, activation = 'tanh')
#########################################################################################################
x_init = [tf.ones((num_points, 1), dtype=tf.float32) * math.pi/2 for _ in range(d)]

# 定义批量生成随机数的函数
def pregenerate_random_variables(N, num_points, d):
    # 预生成所有时间步,所有样本路径对应的布朗运动增量
    all_w = np.random.normal(0, 1, (N, num_points, d)) * sqrt_h

    # 转换为TensorFlow常量
    all_w = tf.constant(all_w, dtype=tf.float32)

    return all_w

##########################################################################################################
# 定义单步训练函数，训练网络Y
def compute_loss0(X, all_w):

    loss_value0 = 0
    for n in range(N):

        t_val = tf.constant(np.ones((num_points, 1)) * (n * h), dtype=tf.float32)
        t_next = tf.constant(np.ones((num_points, 1)) * ((n + 1) * h), dtype=tf.float32)

        #准备单步训练函数的输入
        x = X[n]
        x_next = X[n+1]
        w = all_w[n]

        with tf.GradientTape(persistent=True) as tape:
            # 监控变量
            variables = x.copy()
            for var in variables:
                tape.watch(var)

            # 准备输入当前时间节点上的输入
            inputs_x = tf.concat(x, axis=1)
            inputs = tf.concat([inputs_x, t_val], axis=1)
            y = model_Y(inputs)

            # 计算解关于x的梯度
            gradients = [tape.gradient(y, var) for var in variables]

            # 准备下一时间节点的输入
            inputs_next_x = tf.concat(x_next, axis=1)
            inputs_next = tf.concat([inputs_next_x, t_next], axis=1)

            y_next = model_Y(inputs_next)


           # 计算自由项f
            f = 0.5 * theta ** 2/d * y - mu * tf.exp(-r * (T_const - t_val)) * sum(tf.cos(x_i) for x_i in x)

            if n < N * (1 - tau):
                f = f - r * tf.reshape(model_Y1(inputs), [num_points, 1]) * math.exp(-tau)
            else:
                f = f - r * tf.exp(-r * (T_const - t_val - tau * I)) * sum(tf.sin(x_i) for x_i in x) * math.exp(-tau)


            # 计算BSDE的残差
            grad_w_sum = tf.constant(0.0, dtype=tf.float32)
            for i in range(d):
                grad_w_sum += gradients[i] * theta_sqrt_d * w[:, i:i+1]

            pde_loss = y - h * f + grad_w_sum - y_next

        del tape
        loss_value0 += tf.reduce_mean(tf.square(pde_loss))  #n<N时,将损失函数定义为残差平方的期望
    loss_value0 += tf.reduce_mean(tf.square(y_next - sum(tf.sin(x_i) for x_i in x_next)))

    return loss_value0

#######################################################################################################
# 定义单步训练函数，训练网络Y1
def compute_loss1(X, all_w):

    loss_value1 = 0
    for n in range(int(N/2)):

        t_val = tf.constant(np.ones((num_points, 1)) * (n * h), dtype=tf.float32)
        t_next = tf.constant(np.ones((num_points, 1)) * ((n + 1) * h), dtype=tf.float32)
        tau_val = tf.constant(np.ones((num_points, 1)) * tau, dtype=tf.float32)

        #准备单步训练函数的输入
        x = X[n]
        x_next = X[n+1]
        w = all_w[n]

        with tf.GradientTape(persistent=True) as tape1:

            # 监控变量
            variables = x.copy()
            for var in variables:
                tape1.watch(var)

            # 准备输入当前时间节点上的输入
            inputs_x = tf.concat(x, axis=1)
            inputs = tf.concat([inputs_x, t_val], axis=1)
            y1 = model_Y1(inputs)

            # 计算解关于x的梯度
            gradients1 = [tape1.gradient(y1, var) for var in variables]

            # 准备下一时间节点的输入
            inputs_next_x = tf.concat(x_next, axis=1)
            inputs_next = tf.concat([inputs_next_x, t_next], axis=1)

            y1_next = model_Y1(inputs_next)


            # 计算自由项f
            f = 0.5 * theta ** 2/d * y1 - mu * tf.exp(-r * (T_const - t_val - tau * I)) * sum(tf.cos(x_i) for x_i in x)\
                - r * tf.exp(-r * (T_const - t_val - 2 * tau * I)) * sum(tf.sin(x_i) for x_i in x) * math.exp(-tau)


            # 计算BSDE的残差
            grad_w_sum1 = tf.constant(0.0, dtype=tf.float32)
            for i in range(d):
                grad_w_sum1 += gradients1[i] * theta_sqrt_d * w[:, i:i+1]

            pde_loss1 = y1 - h * f + grad_w_sum1 - y1_next

        del tape1

        loss_value1 += tf.reduce_mean(tf.square(pde_loss1))  #n<N/2时,将损失函数定义为残差平方的期望

    loss_value1 += tf.reduce_mean(tf.square(y1_next - sum(tf.sin(x_i) for x_i in x_next)))

    return loss_value1

#######################################################################################################
# 构造Xs的路径样本
# 预分配内存用于存储变量
x_init = [tf.reshape(tf.constant(np.random.normal(math.pi/2, math.sqrt(0) * math.sqrt(h), (num_points, 1)), \
                                    dtype=tf.float32), (num_points, 1)) for _ in range(d)]
X = [x_init]

# 预生成所有随机数
all_w = pregenerate_random_variables(N+1, num_points, d)

for k in range(N+1):
    x = X[-1]

    x_next = []
    for i in range(d):
        x_next.append(x[i] + mu * h * I + theta * all_w[k, :, i:i+1])
    X.append(x_next)


###########################################################################################
#参数训练过程 （阶段j=1）
start_time1 = time.time()
loss_history = []
relative_L1_error_history = []

# 训练阶段 j=1
# 使用Adam优化器
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)

epochs = 4000
for epoch in range(epochs):

    if epoch > 0 and epoch % 2000 == 0:
        current_lr = optimizer.learning_rate.numpy()
        new_lr = current_lr * 0.5
        optimizer.learning_rate.assign(new_lr)


    with tf.GradientTape(persistent=True) as tape:

        Loss_value1 = compute_loss1(X, all_w)

        # 应用随机梯度下降更新一次神经网络Y的参数
        grads1 = tape.gradient(Loss_value1, model_Y1.trainable_variables)
        grads1 = [tf.clip_by_value(grad, -1, 1) for grad in grads1]
        optimizer.apply_gradients(zip(grads1, model_Y1.trainable_variables))

    del tape

end_time1 = time.time()
elapsed_time1 = end_time1 - start_time1
print(f"Training completed in {elapsed_time1:.2f} seconds")

###################################################################################################
# 训练阶段 (j=0)
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
start_time0 = time.time()

epochs = 4000
for epoch in range(epochs):

    if epoch > 0 and epoch % 4000 == 0:
        #The learning rate decay strategy is adopted dynamically based on the actual training performance,
        # in some cases, no decay is applied if the model converges well
        current_lr = optimizer.learning_rate.numpy()
        new_lr = current_lr * 0.5
        optimizer.learning_rate.assign(new_lr)


    with tf.GradientTape(persistent=True) as tape:

        Loss_value0 = compute_loss0(X, all_w)

        # 应用随机梯度下降更新一次神经网络Y的参数
        grads0 = tape.gradient(Loss_value0, model_Y.trainable_variables)
        grads0 = [tf.clip_by_value(grad, -1, 1) for grad in grads0]
        optimizer.apply_gradients(zip(grads0, model_Y.trainable_variables))

    del tape


end_time0 = time.time()
elapsed_time0 = end_time0 - start_time0
print(f"Training completed in {elapsed_time0:.2f} seconds")
#######################################################################################################

#######################################################################################################
# 误差可视化,绘图
def simulate_Y(T=1, theta=1, N=80, d=1, num_simulations=1):
    t = np.linspace(0, T, N+1)
    h = T / N

    # 预分配内存
    X_true = np.ones((N+1, d)) * math.pi/2
    Y_pred = np.zeros(N+1)
    Y_true = np.zeros(N+1)

    Y1_pred = np.zeros(N+1)
    Y1_true = np.zeros(N+1)

    for i in range(N+1):
        # 计算真实值
        Y_true[i] = np.exp(-r * (T - i * h)) * np.sum(np.sin(X_true[i]))
        Y1_true[i] = np.exp(-r * (T - i * h - tau)) * np.sum(np.sin(X_true[i]))

        # 计算预测值
        x_input = tf.constant(X_true[i].reshape(1, d), dtype=tf.float32)
        t_tensor = tf.reshape(tf.constant(i * h, dtype=tf.float32), (1,1))
        inputs_text = tf.concat([x_input, t_tensor], axis=1)
        Y_pred[i] = model_Y(inputs_text).numpy()
        Y1_pred[i] = model_Y1(inputs_text).numpy()

        if i < N:
            # 更新X
            w_val = np.sqrt(h) * np.random.normal(0, 1, d)
            X_true[i+1] = X_true[i] + mu * h + theta/math.sqrt(d) * w_val

    return t, X_true, Y_pred, Y_true, Y1_pred, Y1_true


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
        t_tensor = tf.reshape(tf.constant(n * h, dtype=tf.float32), (1,1))
        inputs_text = tf.concat([x_test, t_tensor], axis=1)

        with tf.GradientTape(persistent=True) as tape:
            tape.watch(x_test)
            u_pred_tf = model_Y(inputs_text)
            u_pred[i] = u_pred_tf.numpy()
            partial_x_u_pred[i] = tape.gradient(u_pred_tf, x_test).numpy()

        del tape

    return x, u_exact, u_pred, partial_x_u_exact, partial_x_u_pred

#####################################################################################################
# 绘图函数,Yt
def plot_results_Yt(num_simulations=1):
    plt.figure(figsize=(12, 8))

    for i in range(num_simulations):
        t, X_true, Y_pred, Y_true, Y1_pred, Y1_true = simulate_Y(T=1, theta=1, N=100, d=1, num_simulations=1)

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
        = simulate_u(T=1, n=0, a=0, b=math.pi, Nx=40, d=1, num_simulations=1)

    x, u_exact_1, u_pred_1, partial_x_u_exact_1, partial_x_u_pred_1 \
        = simulate_u(T=1, n=20, a=0, b=math.pi, Nx=40, d=1, num_simulations=1)

    x, u_exact_2, u_pred_2, partial_x_u_exact_2, partial_x_u_pred_2 \
        = simulate_u(T=1, n=40, a=0, b=math.pi, Nx=40, d=1, num_simulations=1)

    x, u_exact_3, u_pred_3, partial_x_u_exact_3, partial_x_u_pred_3 \
        = simulate_u(T=1, n=59, a=0, b=math.pi, Nx=40, d=1, num_simulations=1)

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