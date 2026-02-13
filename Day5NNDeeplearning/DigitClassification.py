import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical
TF_ENABLE_ONEDNN_OPTS=0
# ----------------------------
# 1. Load and preprocess data
# ----------------------------
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize pixel values to range [0, 1]
x_train = x_train.astype('float32') / 255.0
x_test  = x_test.astype('float32')  / 255.0

# Flatten the 28x28 images into 784-dimensional vectors
x_train = x_train.reshape(x_train.shape[0], -1)  # shape: (60000, 784)
x_test  = x_test.reshape(x_test.shape[0], -1)    # shape: (10000, 784)

# Option 1: Use sparse categorical crossentropy (no one-hot encoding)
# We'll keep integer labels for simplicity.
# Option 2: Uncomment below to one-hot encode labels
# y_train = to_categorical(y_train, 10)
# y_test  = to_categorical(y_test, 10)

# ---------------------------------
# 2. Build the neural network model
# ---------------------------------
model = Sequential([
    Dense(128, activation='relu', input_shape=(784,)),  # hidden layer
    Dense(10, activation='softmax')                     # output layer
])

# ---------------------------------
# 3. Compile the model
# ---------------------------------
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',   # use 'categorical_crossentropy' if one-hot
              metrics=['accuracy'])

model.summary()

# ----------------------------
# 4. Train the model
# ----------------------------
history = model.fit(x_train, y_train,
                    epochs=10,
                    batch_size=32,
                    validation_split=0.2,   # use 20% of training data for validation
                    verbose=1)

# ----------------------------
# 5. Evaluate on test data
# ----------------------------
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest accuracy: {test_acc:.4f}")
print(f"Test loss: {test_loss:.4f}")

# ----------------------------
# 6. Plot training history
# ----------------------------
plt.figure(figsize=(12,4))

plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.title('Loss over epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.title('Accuracy over epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.show()

# ----------------------------
# 7. Visualize some predictions
# ----------------------------
# Get predictions for test set
y_pred_probs = model.predict(x_test)
y_pred = np.argmax(y_pred_probs, axis=1)   # class with highest probability

# Show a few test images with true and predicted labels
num_images = 10
plt.figure(figsize=(15, 4))
for i in range(num_images):
    plt.subplot(2, 5, i+1)
    # Reshape back to 28x28 for display
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    plt.title(f"True: {y_test[i]}, Pred: {y_pred[i]}")
    plt.axis('off')
plt.tight_layout()
plt.show()