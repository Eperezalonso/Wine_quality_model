## Experimental Setup
A Grid Search was conducted to evaluate the impact of various hyperparameters on model performance:
* **Neurons:** 4, 8, 16
* **Learning Rate ($\alpha$):** 0.01, 0.1, 0.5
* **Epochs:** 500, 1000

The model uses the Sigmoid activation function and Mean Squared Error (MSE) to calculate loss.

## Results and Analysis
The experiments demonstrated that the model is highly sensitive to the learning rate.
* **Convergence:** Configurations with $\alpha = 0.5$ achieved perfect classification (F1 Score: 1.00) faster than lower learning rates.
* **Complexity:** Increasing the neuron count to 16 provided the most stable learning path.