import matplotlib.pyplot as plt
import numpy as np
import random

class Perceptron:
    def __init__(self, num_inputs, learning_rate=0.01):
        """
        Initialize the perceptron
        :param num_inputs: number of input features (e.g., 2 for x, y)
        :param learning_rate: how fast it learns
        """
        self.learning_rate = learning_rate
        self.bias = 1.0  # fixed bias input

        # Initialize random weights: one for each input + one for bias
        self.weights = [random.uniform(-1, 1) for _ in range(num_inputs + 1)]
        # weights[0] and weights[1] -> for x and y
        # weights[2] -> for bias

    def activate(self, inputs):
        """
        Step activation function: returns 1 if sum > 0, else 0
        """
        total = 0.0
        for i in range(len(inputs)):
            total += inputs[i] * self.weights[i]
        total += self.bias * self.weights[-1]  # add bias term
        return 1 if total > 0 else 0

    def predict(self, x, y):
        """
        Convenience method to make prediction from raw (x, y) point
        """
        inputs = [x, y, self.bias]  # bias is always 1
        return self.activate(inputs)

    def train(self, inputs, desired):
        """
        Train one step
        :param inputs: list of inputs [x, y] (bias will be added inside)
        :param desired: correct label (0 or 1)
        """
        # Add bias input automatically
        inputs_with_bias = inputs + [self.bias]

        guess = self.activate(inputs_with_bias)
        error = desired - guess

        # Only update if wrong
        if error != 0:
            for i in range(len(self.weights)):
                self.weights[i] += self.learning_rate * error * inputs_with_bias[i]

# -------------------------------
# Simulate the behavior of XYPlotter
# -------------------------------

# Define the visible range (like xMin, xMax, yMin, yMax in your original code)
xMin, xMax = 0, 100
yMin, yMax = 0, 200

# Number of random points
numPoints = 500
learningRate = 0.01

# Generate random points within the visible area
np.random.seed(42)  # for reproducible results
xPoints = np.random.uniform(xMin, xMax, numPoints)
yPoints = np.random.uniform(yMin, yMax, numPoints)

ptron = Perceptron(num_inputs=2, learning_rate=0.01)

# Define the line function: f(x) = 1.2 * x + 50
def f(x):
    return 1.2 * x + 50

# Labels: 1 if above line, 0 if below
desired = np.where(yPoints > f(xPoints), 1, 0)

# === Train the Perceptron ===
training_inputs = [[x, y] for x, y in zip(xPoints, yPoints)]

# Apply normalization to training data
x_norm = (xPoints - 50) / 50
y_norm = (yPoints - 100) / 100

# for i in range(30000):  # train 10,000 iterations
#     idx = random.randint(0, numPoints - 1)
#     ptron.train(training_inputs[idx], desired[idx])
for epoch in range(20):
    for x, y, target in zip(x_norm, y_norm, desired):
        ptron.train([x, y], target)

# === Plot Results ===
fig, ax = plt.subplots(figsize=(10, 8))
ax.set_xlim(0, 100)
ax.set_ylim(0, 200)
ax.set_title("Perceptron Learned Decision Boundary")

# Plot the true line
x_line = np.array([0, 100])
ax.plot(x_line, f(x_line), 'k-', linewidth=2, label='True: y = 1.2x + 50')

# Plot points colored by perceptron's prediction
predictions = [ptron.predict(x, y) for x, y in zip(xPoints, yPoints)]
colors = ['blue' if pred == 0 else 'red' for pred in predictions]
ax.scatter(xPoints, yPoints, c=colors, s=20, alpha=0.7)

# Plot the learned decision boundary
# The perceptron learns: w0*x + w1*y + w2*bias = 0 → y = - (w0/w1)x - (w2/w1)
w0, w1, w2 = ptron.weights
if abs(w1) > 1e-8:
    x_decision = np.array([0, 100])
    y_decision = -(w0/w1) * x_decision - (w2/w1)
    ax.plot(x_decision, y_decision, 'g--', linewidth=2, label='Learned Boundary')

ax.legend()
ax.grid(True, alpha=0.3)
plt.show()

print("Perceptron weights:", ptron.weights)

# === TEST ON 500 BRAND NEW POINTS (Unseen Data) ===
print("TESTING ON 500 BRAND NEW POINTS + COUNTING ERRORS")
print("="*60)

# Normalization
def to_norm(x, y):
    return (x - 50)/50, (y - 100)/100

counter = 500
errors = 0

# Lists to store test points for plotting
x_test = []
y_test = []
colors = []

for i in range(counter):
    x = np.random.uniform(0, 100)
    y = np.random.uniform(0, 200)
    
    # Perceptron guess using normalized inputs
    xn, yn = to_norm(x, y)                    # ← your normalization function
    guess = ptron.activate([xn, yn, 1.0])      # ← includes bias
    
    # Determine color (black = above (1), blue = below (0))
    color = 'black' if guess == 1 else 'blue'
    
    # Count error exactly like your JS code:
    # Error if: (point above line but guessed below) OR (point below line but guessed above)
    if (y > f(x) and guess == 0) or (y <= f(x) and guess == 1):
        errors += 1
    
    # Save for plotting
    x_test.append(x)
    y_test.append(y)
    colors.append(color)

# Calculate and print accuracy
accuracy = (counter - errors) / counter * 100
print(f"Errors: {errors}/{counter}")
print(f"ACCURACY: {accuracy:.2f}%")

# === PLOT THE RESULT ===
plt.figure(figsize=(12, 8))
plt.xlim(0, 100)
plt.ylim(0, 200)
plt.title(f"Perceptron Test on 500 New Points → {accuracy:.2f}% Correct ({errors} errors)", fontsize=14)
plt.xlabel("X")
plt.ylabel("Y")

# True line
x_line = np.linspace(0, 100, 100)
plt.plot(x_line, f(x_line), 'k-', linewidth=3, label='True Line: y = 1.2x + 50')

# Test points (with slight edge for visibility)
plt.scatter(x_test, y_test, c=colors, s=40, alpha=0.85, edgecolors='white', linewidth=0.5)

# Highlight errors in bright red (optional but cool!)
error_x = [x_test[i] for i in range(counter) if (y_test[i] > f(x_test[i]) and colors[i] == 'blue') or 
                                                (y_test[i] <= f(x_test[i]) and colors[i] == 'black')]
error_y = [y_test[i] for i in range(counter) if (y_test[i] > f(x_test[i]) and colors[i] == 'blue') or 
                                                (y_test[i] <= f(x_test[i]) and colors[i] == 'black')]
plt.scatter(error_x, error_y, c='red', s=80, marker='x', linewidth=3, label=f'Errors ({errors})')

plt.legend()
plt.grid(True, alpha=0.3)
plt.show()