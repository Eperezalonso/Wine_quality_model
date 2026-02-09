import pandas as pd
import torch
import matplotlib.pyplot as plt
import numpy as np
import time
from datetime import datetime
from collections import defaultdict

# read the file
try:
    df = pd.read_csv('restaurant.csv')
except FileNotFoundError:
    print("Error: 'restaurant_data.csv' not found. Please create the file.")
    exit()

#pre process
# columns
binary_cols = ['alt', 'bar', 'fri', 'hungry', 'rain', 'reservation', 'willwait']
for col in binary_cols: # make binary
    df[col] = df[col].map({'Yes': 1, 'No': 0})

# new columns for every choice bc more than 2 options for some columns --> create input vectors
df = pd.get_dummies(df)

# x is input features, y is target column to predict(will wait)
X = torch.tensor(df.drop('willwait', axis=1).astype(float).values, dtype=torch.float32)
y = torch.tensor(df['willwait'].astype(float).values, dtype=torch.float32).view(-1, 1)

# try different hyperparameters
neuron_options = [4, 8, 16]      # neurons in the single hidden layer
alpha_options = [0.01, 0.1, 0.5] # learning rate (α)
epoch_options = [500, 1000]      # number of epochs --> how many times the network sees the whole dataset

# --- Training timing (start) ---
training_start = time.time()
training_start_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
print("=" * 60)
print(f"  Training started:  {training_start_str}")
print("=" * 60)

print(f"\n{'Neurons':<8} | {'Alpha':<6} | {'Epochs':<7} | {'Accuracy':<8} | {'F1 Score':<8} | {'Time(s)'}")
print("-" * 65)

best_f1 = -1
best_loss_history = []
best_time_epoch = []
best_params_text = ""
# Best run per neuron (for 3 lines per graph)
best_f1_per_neuron = {h: -1 for h in neuron_options}
best_loss_history_by_neuron = {h: [] for h in neuron_options}
best_time_epoch_by_neuron = {h: [] for h in neuron_options}
# Every run: (h_dim, alpha, num_epochs, duration_sec, final_loss) for time/loss vs alpha
all_runs = []

# try every combo = grid search
for h_dim in neuron_options:
    for alpha in alpha_options:
        for num_epochs in epoch_options:
            
            torch.manual_seed(42) # make random weights the same every time this runs

            # weights and bias for input to hidden layer
            W1 = torch.randn(X.shape[1], h_dim) * 0.1
            b1 = torch.zeros(h_dim)

            # weights and bias for hidden to output layer
            W2 = torch.randn(h_dim, 1) * 0.1
            b2 = torch.zeros(1)

            current_loss_history = []
            current_time_epoch = []  # (epoch, elapsed_sec) every 100 epochs
            run_start = time.time()

            # backpropogation, training loop
            for epoch in range(num_epochs):
                # forward
                # linear combo
                h_input = torch.mm(X, W1) + b1

                # sigmoid turns number into between 0 and 1
                h_output = torch.sigmoid(h_input)
                
                # final prediction
                y_hat = torch.sigmoid(torch.mm(h_output, W2) + b2)
                
                error = y - y_hat
                
                # backward pass using error, update rule
                # calculate gradient using derivative of sigmoid y(1-y)
                d_out = error * (y_hat * (1 - y_hat))
                
                # distribute error into hidden layer, uses chain rule
                d_hid = torch.mm(d_out, W2.t()) * (h_output * (1 - h_output))

                # update all weights with w = w + (alpha*error*input), learning step
                W2 += alpha * torch.mm(h_output.t(), d_out) / len(X)
                b2 += alpha * d_out.mean(0)
                W1 += alpha * torch.mm(X.t(), d_hid) / len(X)
                b1 += alpha * d_hid.mean(0)
                
                # save MSE and elapsed time for every 100
                if epoch % 100 == 0:
                    current_loss_history.append((error**2).mean().item())
                    current_time_epoch.append((epoch, time.time() - run_start))

            run_duration = time.time() - run_start
            final_loss = current_loss_history[-1] if current_loss_history else 0.0
            all_runs.append((h_dim, alpha, num_epochs, run_duration, final_loss))

            # evaluate (on training data)
            with torch.no_grad(): # weights not updating
                final_h = torch.sigmoid(torch.mm(X, W1) + b1)
                preds = torch.sigmoid(torch.mm(final_h, W2) + b2).round()
                
                tp = ((preds == 1) & (y == 1)).sum().item() # true pos
                tn = ((preds == 0) & (y == 0)).sum().item() # true neg
                fp = ((preds == 1) & (y == 0)).sum().item() # false pos
                fn = ((preds == 0) & (y == 1)).sum().item() # false neg

                accuracy = (tp + tn) / len(y)
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0

                # harmonic mean of precision and recall
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

                print(f"{h_dim:<8} | {alpha:<6} | {num_epochs:<7} | {accuracy:<8.2f} | {f1:<8.2f} | {run_duration:.2f}")
                
                # keep best overall and best per neuron
                if f1 > best_f1:
                    best_f1 = f1
                    best_loss_history = current_loss_history
                    best_time_epoch = current_time_epoch.copy()
                    best_params_text = f"Best Config: Neurons={h_dim}, Alpha={alpha}, Epochs={num_epochs}\nFinal F1 Score: {f1:.2f}"
                if f1 > best_f1_per_neuron[h_dim]:
                    best_f1_per_neuron[h_dim] = f1
                    best_loss_history_by_neuron[h_dim] = current_loss_history.copy()
                    best_time_epoch_by_neuron[h_dim] = current_time_epoch.copy()

# --- Training timing (end) ---
training_end = time.time()
training_end_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
total_duration = training_end - training_start
print("-" * 65)
print(f"\n  Training ended:    {training_end_str}")
print(f"  Total duration:   {total_duration:.2f} s")
print("=" * 60)

# Colors for the 3 neuron lines
neuron_colors = {4: '#FF1493', 8: '#2E86AB', 16: '#28A745'}

# --- Figure 1: Loss vs Epoch — 3 lines (one per neuron) ---
fig1, ax1 = plt.subplots(figsize=(10, 6))

timing_text = f"Training started:  {training_start_str}\nTraining ended:    {training_end_str}\nTotal duration:   {total_duration:.2f} s"
ax1.annotate(timing_text,
             xy=(0.5, 0.98),
             xycoords='axes fraction',
             ha='center', va='top',
             bbox=dict(boxstyle="round,pad=0.6", fc="white", ec="#2F4F4F", alpha=0.9),
             fontsize=9,
             fontweight='bold',
             color="#2F4F4F",
             family='monospace')

for h_dim in neuron_options:
    hist = best_loss_history_by_neuron[h_dim]
    if hist:
        ax1.plot(hist, color=neuron_colors[h_dim], linewidth=2.5, label=f'{h_dim} neurons')

ax1.set_facecolor('#FFDAB9')
ax1.set_title("Neural Network Training Progress — Loss vs Epoch", fontsize=14, fontweight='bold', color='#2F4F4F')
ax1.set_xlabel("Epochs (x100)", fontsize=11, fontweight='bold')
ax1.set_ylabel("Loss (MSE)", fontsize=11, fontweight='bold')
ax1.annotate(best_params_text,
             xy=(0.62, 0.55),
             xycoords='axes fraction',
             bbox=dict(boxstyle="round,pad=0.8", fc="white", ec="#90EE90", alpha=0.3),
             fontsize=10,
             fontweight='bold',
             color="#2F4F4F")
ax1.grid(True, linestyle='--', alpha=0.6, color='#90EE90')
ax1.legend(facecolor='white', framealpha=0.5)
plt.tight_layout(rect=[0, 0, 1, 0.92])

# --- Figure 2: Time vs Epoch — 3 lines (one per neuron), same as Fig 1 but Y = time ---
fig2, ax2 = plt.subplots(figsize=(10, 6))
for h_dim in neuron_options:
    te = best_time_epoch_by_neuron[h_dim]
    if te:
        epochs_plot = [e for e, _ in te]
        times_plot = [t for _, t in te]
        ax2.plot(epochs_plot, times_plot, color=neuron_colors[h_dim], linewidth=2.5, marker='o', markersize=5, label=f'{h_dim} neurons')

ax2.set_facecolor('#E8F4F8')
ax2.set_title("Training Time vs Epoch (by neurons)", fontsize=14, fontweight='bold', color='#2F4F4F')
ax2.set_xlabel("Epoch", fontsize=11, fontweight='bold')
ax2.set_ylabel("Elapsed time (seconds)", fontsize=11, fontweight='bold')
ax2.grid(True, linestyle='--', alpha=0.6, color='#2E86AB')
ax2.legend(facecolor='white', framealpha=0.8)
plt.tight_layout()

# --- Figure 3: Time (Y) vs Alpha (X) — 3 lines (one per neuron) ---
# Aggregate: one point per (neuron, alpha) = mean time over the 2 epoch options
time_by_neuron_alpha = defaultdict(list)  # (h_dim, alpha) -> [times]
for h_dim, alpha, num_epochs, run_duration, final_loss in all_runs:
    time_by_neuron_alpha[(h_dim, alpha)].append(run_duration)

fig3, ax3 = plt.subplots(figsize=(10, 5))
for h_dim in neuron_options:
    alphas_sorted = sorted(alpha_options)
    times = [np.mean(time_by_neuron_alpha[(h_dim, a)]) for a in alphas_sorted]
    ax3.plot(alphas_sorted, times, color=neuron_colors[h_dim], linewidth=2.5, marker='o', markersize=8, label=f'{h_dim} neurons')

ax3.set_facecolor('#E8F4F8')
ax3.set_title("Training Time vs Alpha (by neurons)", fontsize=14, fontweight='bold', color='#2F4F4F')
ax3.set_xlabel("Alpha (learning rate)", fontsize=11, fontweight='bold')
ax3.set_ylabel("Time (seconds)", fontsize=11, fontweight='bold')
ax3.grid(True, linestyle='--', alpha=0.6, color='#2E86AB')
ax3.legend(facecolor='white', framealpha=0.8)
plt.tight_layout()

# --- Figure 4: Loss (Y) vs Alpha (X) — 3 lines (one per neuron) ---
loss_by_neuron_alpha = defaultdict(list)
for h_dim, alpha, num_epochs, run_duration, final_loss in all_runs:
    loss_by_neuron_alpha[(h_dim, alpha)].append(final_loss)

fig4, ax4 = plt.subplots(figsize=(10, 5))
for h_dim in neuron_options:
    alphas_sorted = sorted(alpha_options)
    losses = [np.mean(loss_by_neuron_alpha[(h_dim, a)]) for a in alphas_sorted]
    ax4.plot(alphas_sorted, losses, color=neuron_colors[h_dim], linewidth=2.5, marker='o', markersize=8, label=f'{h_dim} neurons')

ax4.set_facecolor('#FFDAB9')
ax4.set_title("Loss (MSE) vs Alpha (by neurons)", fontsize=14, fontweight='bold', color='#2F4F4F')
ax4.set_xlabel("Alpha (learning rate)", fontsize=11, fontweight='bold')
ax4.set_ylabel("Loss (MSE)", fontsize=11, fontweight='bold')
ax4.grid(True, linestyle='--', alpha=0.6, color='#90EE90')
ax4.legend(facecolor='white', framealpha=0.8)
plt.tight_layout()

# Show all figures at once
plt.show()