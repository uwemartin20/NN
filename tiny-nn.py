import numpy as np

class TinyNeuralNetwork:
    def __init__(self):
        # 2 inputs → 4 hidden → 2 outputs (zero, one)
        self.W1 = np.random.randn(2, 4) / np.sqrt(2)
        self.b1 = np.zeros((1, 4))
        self.W2 = np.random.randn(4, 2) / np.sqrt(4)
        self.b2 = np.zeros((1, 2))
        
        self.lr = 3.0
        self.epochs = 2000

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # stable

    def sigmoid_deriv(self, x):
        return x * (1 - x)

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self.sigmoid(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = self.sigmoid(self.z2)
        return self.a2

    def train(self, X, y):
        for epoch in range(self.epochs):
            # Forward
            output = self.forward(X)
            
            # Backward
            error = output - y
            d_output = error * self.sigmoid_deriv(output)
            
            error_hidden = d_output @ self.W2.T
            d_hidden = error_hidden * self.sigmoid_deriv(self.a1)
            
            # Update
            self.W2 -= self.a1.T @ d_output * self.lr
            self.b2 -= np.sum(d_output, axis=0, keepdims=True) * self.lr
            self.W1 -= X.T @ d_hidden * self.lr
            self.b1 -= np.sum(d_hidden, axis=0, keepdims=True) * self.lr
            
            if epoch % 400 == 0:
                loss = np.mean((output - y) ** 2)
                print(f"Epoch {epoch} → Loss: {loss:.6f}")

    def predict(self, X):
        prob = self.forward(X)
        return {
            "zero": float(prob[0][0]),
            "one":  float(prob[0][1])
        }

# === TRAINING DATA (exactly like brain.js) ===
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

# One-hot encoded outputs: [zero, one]
y = np.array([
    [1, 0],  # [0,0] → zero
    [0, 1],  # [0,1] → one
    [0, 1],  # [1,0] → one
    [1, 0]   # [1,1] → zero
])

# === CREATE AND TRAIN THE NETWORK ===
print("Training tiny neural network...")
nn = TinyNeuralNetwork()
nn.train(X, y)

print("\n" + "="*50)
print("TESTING THE NETWORK")
print("="*50)

test_cases = [
    ([0, 0], "zero"),
    ([0, 1], "one"),
    ([1, 0], "one"),
    ([1, 1], "zero")
]

for inp, expected in test_cases:
    result = nn.predict(np.array([inp]))
    zero_prob = result["zero"]
    one_prob = result["one"]
    predicted = "one" if one_prob > zero_prob else "zero"
    print(f"Input: {inp} → zero: {zero_prob:.4f}, one: {one_prob:.4f} → Predicted: {predicted} (Expected: {expected})")