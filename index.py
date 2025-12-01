import numpy as np
import matplotlib.pyplot as plt
from trainer import Trainer

# === Generate some data that lies near a line ===
np.random.seed(42)
x_data = np.random.uniform(0, 100, 300)
true_slope = 1.8
true_intercept = 30
noise = np.random.normal(0, 20, 300)
y_data = true_slope * x_data + true_intercept + noise

# === Create and train the model ===
trainer = Trainer(x_data, y_data, learning_rate=0.0001)  # slightly higher LR works better

print("Starting training...")
costs = trainer.train(iterations=1000)

# === Final result ===
print(f"\nFINAL RESULT:")
print(f"True line   → y = {true_slope}x + {true_intercept}")
print(f"Learned line → y = {trainer.weight:.4f}x + {trainer.bias:.4f}")
print(f"Final Cost: {trainer.cost:.6f}")

# === Plot everything ===
plt.figure(figsize=(12, 5))

# Plot 1: Data + True vs Learned Line
plt.subplot(1, 2, 1)
plt.scatter(x_data, y_data, color='lightblue', label='Data points', alpha=0.7)
x_line = np.linspace(0, 100, 100)
plt.plot(x_line, true_slope * x_line + true_intercept, 'r--', linewidth=2, label='True line')
plt.plot(x_line, trainer.weight * x_line + trainer.bias, 'g-', linewidth=3, label='Learned line')
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Linear Regression Result")
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Cost over time
plt.subplot(1, 2, 2)
plt.plot(costs, color='purple')
plt.title("Cost (MSE) vs Iteration")
plt.xlabel("Iteration")
plt.ylabel("Cost")
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()