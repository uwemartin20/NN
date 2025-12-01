import numpy as np

class Trainer:
    def __init__(self, x_array, y_array, learning_rate=0.0001):
        self.x = np.array(x_array)
        self.y = np.array(y_array)
        self.n = len(self.x)                    # number of points
        self.lr = learning_rate
        
        # Initialize weights
        self.weight = np.random.randn()         # slope (w)
        self.bias = np.random.randn()           # intercept (b)
        self.cost = 0.0

    def predict(self, x):
        return self.weight * x + self.bias

    def cost_error(self):
        """Mean Squared Error"""
        predictions = self.predict(self.x)
        errors = self.y - predictions
        return np.mean(errors ** 2)

    def update_weights(self):
        """Batch Gradient Descent Step"""
        predictions = self.predict(self.x)
        errors = self.y - predictions
        
        # ∂Cost/∂w = -2 * Σ(error * x) / n
        w_deriv = -2 * np.mean(errors * self.x)
        # ∂Cost/∂b = -2 * Σ(error) / n
        b_deriv = -2 * np.mean(errors)
        
        # Update rule
        self.weight -= w_deriv * self.lr
        self.bias   -= b_deriv * self.lr

    def train(self, iterations=1000):
        """Train for given number of iterations"""
        costs = []
        for i in range(iterations):
            self.update_weights()
            self.cost = self.cost_error()
            costs.append(self.cost)
            
            if (i+1) % 200 == 0 or i == 0:
                print(f"Iteration {i+1:4d} → Cost: {self.cost:.6f} | w: {self.weight:.4f}, b: {self.bias:.4f}")
        
        return costs