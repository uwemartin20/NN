import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.datasets import mnist

# Load dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize pixel values (0-255 to 0-1)
x_train = x_train / 255.0
x_test = x_test / 255.0

# Check shapes
print(x_train.shape, y_train.shape)  # (60000,28,28) (60000,)

model = Sequential([
    Flatten(input_shape=(28,28)),  # Flatten 28x28 image to 784
    Dense(256, activation='relu'),      # First hidden layer
    Dropout(0.2),                       # Prevent overfitting
    Dense(128, activation='relu'),      # Second hidden layer
    Dropout(0.2),
    Dense(10, activation='softmax') # Output layer (10 classes for digits 0-9)
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',  # for integer labels
    metrics=['accuracy']
)

history = model.fit(
    x_train, y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.1
)

test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test accuracy: {test_acc*100:.2f}%")

model.save("mnist_model.h5")