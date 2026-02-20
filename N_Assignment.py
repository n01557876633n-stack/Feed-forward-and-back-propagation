import numpy as np

# ===== Inputs
x1 = 0.05
x2 = 0.10
x = np.array([x1, x2])

# ===== Random Weights
w1 = np.random.uniform(-0.5, 0.5, (2, 2))
w2 = np.random.uniform(-0.5, 0.5, (2, 2))

# ===== Biases
b1 = 0.5
b2 = 0.7

# ===== Hidden Layer (step by step)

# weighted sum
net_hidden = np.dot(x, w1)
net_hidden = net_hidden + b1

# activation
hidden_output = np.tanh(net_hidden)

# ===== Output Layer (step by step)

net_output = np.dot(hidden_output, w2)
net_output = net_output + b2

final_output = np.tanh(net_output)

# ===== Print Results
print("Hidden Output:", hidden_output)
print("Final Output:", final_output)