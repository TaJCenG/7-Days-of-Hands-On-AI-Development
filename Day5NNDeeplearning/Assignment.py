import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.optimizers import Adam
TF_ENABLE_ONEDNN_OPTS=0
# ------------------------------
# 1. Load & preprocess (as before)
# ------------------------------
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.astype('float32') / 255.0
x_test  = x_test.astype('float32')  / 255.0
x_train = x_train.reshape(-1, 784)
x_test  = x_test.reshape(-1, 784)

# ------------------------------
# 2. Define a function to build models
# ------------------------------
def build_model(hidden_layers=[128], activation='relu'):
    """
    hidden_layers: list of neuron counts per hidden layer, e.g. [128, 64]
    activation: activation function for hidden layers (e.g. 'relu', 'sigmoid')
    """
    model = Sequential()
    model.add(Dense(hidden_layers[0], activation=activation, input_shape=(784,)))
    for units in hidden_layers[1:]:
        model.add(Dense(units, activation=activation))
    model.add(Dense(10, activation='softmax'))
    return model

# ------------------------------
# 3. Experiment setups
# ------------------------------
configs = [
    {"name": "1 layer (128) – ReLU",    "layers": [128],          "activation": "relu"},
    {"name": "2 layers (128, 64) – ReLU", "layers": [128, 64],    "activation": "relu"},
    {"name": "3 layers (128,64,32) – ReLU", "layers": [128,64,32], "activation": "relu"},
    {"name": "2 layers (128,64) – Sigmoid", "layers": [128,64],   "activation": "sigmoid"},
]

results = {}

for cfg in configs:
    print(f"\n--- Training: {cfg['name']} ---")
    model = build_model(cfg['layers'], cfg['activation'])
    model.compile(optimizer=Adam(),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    history = model.fit(x_train, y_train,
                        epochs=10,
                        batch_size=32,
                        validation_split=0.2,
                        verbose=1)
    
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")
    
    results[cfg['name']] = {
        'history': history,
        'test_acc': test_acc,
        'test_loss': test_loss
    }

# ------------------------------
# 4. Plot comparison of validation accuracy & loss
# ------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Plot validation accuracy
for name, res in results.items():
    axes[0].plot(res['history'].history['val_accuracy'], label=name)
axes[0].set_title('Validation Accuracy over Epochs')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()

# Plot validation loss
for name, res in results.items():
    axes[1].plot(res['history'].history['val_loss'], label=name)
axes[1].set_title('Validation Loss over Epochs')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()

plt.tight_layout()
plt.show()

# Print final test accuracies
print("\n=== Final Test Accuracies (10 epochs) ===")
for name, res in results.items():
    print(f"{name:30}: {res['test_acc']:.4f}")