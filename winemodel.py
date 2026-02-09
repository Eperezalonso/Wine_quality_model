import pandas as pd
import torch
import matplotlib.pyplot as plt
import numpy as np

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

print(f"{'Neurons':<8} | {'Alpha':<6} | {'Epochs':<7} | {'Accuracy':<8} | {'F1 Score'}")
print("-" * 55)

best_f1 = -1
best_loss_history = []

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
                
                # save MSE for every 100
                if epoch % 100 == 0:
                    current_loss_history.append((error**2).mean().item())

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

                print(f"{h_dim:<8} | {alpha:<6} | {num_epochs:<7} | {accuracy:<8.2f} | {f1:.2f}")
                
                # keep best graph for end
                if f1 > best_f1:
                    best_f1 = f1
                    best_loss_history = current_loss_history
                    best_params_text = f"Best Config: Neurons={h_dim}, Alpha={alpha}, Epochs={num_epochs}\nFinal F1 Score: {f1:.2f}"

plt.figure(figsize=(10, 6))

plt.plot(best_loss_history, color='#FF1493', linewidth=3, label='MSE Loss')

plt.gca().set_facecolor('#FFDAB9') 

plt.title("Neural Network Training Progress", fontsize=14, fontweight='bold', color='#2F4F4F')
plt.xlabel("Epochs (x100)", fontsize=11, fontweight='bold')
plt.ylabel("Loss (MSE)", fontsize=11, fontweight='bold')

plt.annotate(best_params_text, 
             xy=(0.62, 0.7), 
             xycoords='axes fraction', 
             bbox=dict(boxstyle="round,pad=0.8", fc="white", ec="#90EE90", alpha=0.3),
             fontsize=10,
             fontweight='bold',
             color="#2F4F4F")

plt.grid(True, linestyle='--', alpha=0.6, color='#90EE90')
plt.legend(facecolor='white', framealpha=0.5)

plt.tight_layout()
plt.show()