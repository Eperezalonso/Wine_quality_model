import pandas as pd
import torch
import matplotlib.pyplot as plt
import numpy as np
import time
from datetime import datetime
from collections import defaultdict
from sklearn.preprocessing import StandardScaler

# 1. Load and Preprocess
try:
    df = pd.read_csv('winequality-red.csv') # Ensure this matches your filename 
except FileNotFoundError:
    print("Error: file not found.")
    exit()

X_raw = df.drop('quality', axis=1).values
y_raw = df['quality'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

X = torch.tensor(X_scaled, dtype=torch.float32)
y = torch.tensor(y_raw, dtype=torch.float32).view(-1, 1)

# 2. Hyperparameters
neuron_options = [4, 8, 16]      
alpha_options = [0.01, 0.1, 0.5] 
epoch_options = [500, 1000]

# --- Training Stats Setup ---
best_mae = float('inf')
best_loss_history = []
best_params_text = ""
best_mae_per_neuron = {h: float('inf') for h in neuron_options}
best_loss_history_by_neuron = {h: [] for h in neuron_options}
best_time_epoch_by_neuron = {h: [] for h in neuron_options}
all_runs = []

print(f"{'Neurons':<8} | {'Alpha':<6} | {'Epochs':<7} | {'MAE':<8} | {'Time(s)'}")
print("-" * 50)

# 3. Training Loop (Grid Search)
for h_dim in neuron_options:
    for alpha in alpha_options:
        for num_epochs in epoch_options:
            torch.manual_seed(42)

            W1 = torch.randn(X.shape[1], h_dim) * 0.1
            b1 = torch.zeros(h_dim)
            W2 = torch.randn(h_dim, 1) * 0.1
            b2 = torch.zeros(1)

            current_loss_history = []
            current_time_epoch = []
            run_start = time.time()

            for epoch in range(num_epochs):
                # Forward Pass
                h_input = torch.mm(X, W1) + b1
                h_output = torch.sigmoid(h_input)
                y_hat = torch.mm(h_output, W2) + b2 # Linear output for regression
                
                error = y - y_hat
                
                # Backward Pass
                # Derivative of Mean Squared Error with Linear Output is just the error
                d_out = error 
                d_hid = torch.mm(d_out, W2.t()) * (h_output * (1 - h_output))

                # Gradient Descent Step
                W2 += alpha * torch.mm(h_output.t(), d_out) / len(X)
                b2 += alpha * d_out.mean(0)
                W1 += alpha * torch.mm(X.t(), d_hid) / len(X)
                b1 += alpha * d_hid.mean(0)
                
                if epoch % 100 == 0:
                    current_loss_history.append((error**2).mean().item())
                    current_time_epoch.append((epoch, time.time() - run_start))

            # Evaluation
            run_duration = time.time() - run_start
            final_mae = torch.abs(y - y_hat).mean().item()
            final_loss = current_loss_history[-1]
            all_runs.append((h_dim, alpha, num_epochs, run_duration, final_loss))

            print(f"{h_dim:<8} | {alpha:<6} | {num_epochs:<7} | {final_mae:<8.2f} | {run_duration:.2f}")

            # Track Best Results (Based on MAE)
            if final_mae < best_mae:
                best_mae = final_mae
                best_W1 = W1
                best_b1 = b1
                best_W2 = W2
                best_b2 = b2
                best_h_dim = h_dim
                best_alpha = alpha

                best_params_text = f"Best Config: Neurons={h_dim}, Alpha={alpha}\nFinal MAE: {final_mae:.2f}"
            
            if final_mae < best_mae_per_neuron[h_dim]:
                best_mae_per_neuron[h_dim] = final_mae
                best_loss_history_by_neuron[h_dim] = current_loss_history
                best_time_epoch_by_neuron[h_dim] = current_time_epoch

import matplotlib.pyplot as plt
import numpy as np

# Assuming neuron_options, best_loss_history_by_neuron, and best_params_text are defined
neuron_colors = {4: '#FF1493', 8: '#2E86AB', 16: '#28A745'}
fig1, ax1 = plt.subplots(figsize=(10, 6))

for h_dim in neuron_options:
    hist = best_loss_history_by_neuron[h_dim]
    if hist:
        ax1.plot(np.log(hist), color=neuron_colors[h_dim], linewidth=2.5, label=f'{h_dim} neurons')

ax1.set_facecolor('#F0F0F0')
ax1.set_title("Wine Quality Training — MSE Loss vs Epoch", fontsize=14, fontweight='bold')
ax1.set_xlabel("Epochs (x100)")
ax1.set_ylabel("Loss (MSE)")
ax1.annotate(best_params_text, xy=(0.6, 0.7), xycoords='axes fraction', 
             bbox=dict(boxstyle="round", fc="white", alpha=0.8))
ax1.legend()

plt.savefig('plot.png')
        
##### Below code used to test your networ: 
#now using your best weight I will try to predict the dataset applying the same transformation etc..

print("apply best weight and bias to unknown dataset")
df_test = pd.read_csv('winequality-red_test.csv') 
X_raw = df_test.drop('quality', axis=1).values
y_raw = df_test['quality'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

X = torch.tensor(X_scaled, dtype=torch.float32)
y = torch.tensor(y_raw, dtype=torch.float32)

W1 = best_W1
b1 = best_b1
W2 = best_W2
b2 = best_b2

h_input = torch.mm(X, W1) + b1
h_output = torch.sigmoid(h_input)
y_hat = torch.mm(h_output, W2) + b2 # Linear output for regression


print(len(y))

m, b = np.polyfit(y, y_hat, 1) 
x_line = np.array([y.min(), y.max()])
y_line = m * x_line + b

y_mean = torch.mean(y)
rsquare = 1 - ( ((y - y_mean) ** 2).sum() / ((y - y_hat) ** 2).sum())
print("r^2:"+str(rsquare))
print("MSE:"+str(((y-y_hat)**2).mean()))
plt.figure(figsize=(5, 5))
plt.plot([y.min(), y.max()], [y.min(), y.max()], color='blue', linewidth=2, label='Ideal Fit Line')
plt.plot(x_line, y_line, color='green', linewidth=2, label='model')
plt.scatter(y, y_hat, s=10, color='red', label='Predictions')
plt.xlabel('True Values')
plt.ylabel('Predicted Values')
plt.title('True vs Predicted Values')
plt.legend()
plt.savefig('error_unknown.png')


print("apply best weight and bias to unknown dataset")
df_train = pd.read_csv('winequality-red.csv') 
X_raw = df_train.drop('quality', axis=1).values
y_raw = df_train['quality'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

X = torch.tensor(X_scaled, dtype=torch.float32)
y = torch.tensor(y_raw, dtype=torch.float32)

W1 = best_W1
b1 = best_b1
W2 = best_W2
b2 = best_b2

h_input = torch.mm(X, W1) + b1
h_output = torch.sigmoid(h_input)
y_hat = torch.mm(h_output, W2) + b2 # Linear output for regression


print(len(y))

m, b = np.polyfit(y, y_hat, 1) 
x_line = np.array([y.min(), y.max()])
y_line = m * x_line + b

y_mean = torch.mean(y)
rsquare = 1 - ( ((y - y_mean) ** 2).sum() / ((y - y_hat) ** 2).sum())
print("r^2:"+str(rsquare))
print("MSE:"+str(((y-y_hat)**2).mean()))
plt.figure(figsize=(5, 5))
plt.plot([y.min(), y.max()], [y.min(), y.max()], color='blue', linewidth=2, label='Ideal Fit Line')
plt.plot(x_line, y_line, color='green', linewidth=2, label='model')
plt.scatter(y, y_hat, s=10, color='red', label='Predictions')
plt.xlabel('True Values')
plt.ylabel('Predicted Values')
plt.title('True vs Predicted Values')
plt.legend()
plt.savefig('error_known.png')
