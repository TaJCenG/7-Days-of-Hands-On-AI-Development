#Fine-tune a pre-trained model on a custom dataset and compare the results with the off-the-shelf model.

# Import necessary libraries
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Model

# Load the pre-trained VGG16 model, exclude the top layer (include_top=False)
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(150, 150, 3))

# Freeze the base model (i.e., layers are not trainable)
for layer in base_model.layers:
    layer.trainable = False

# Add new custom layers for fine-tuning
x = layers.Flatten()(base_model.output)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.5)(x)  # Add dropout to reduce overfitting
x = layers.Dense(1, activation='sigmoid')(x)  # Binary classification (change to 'softmax' for multi-class)

# Combine base model and custom layers
fine_tune_model = Model(inputs=base_model.input, outputs=x)

# Compile the model with Adam optimizer and binary cross-entropy loss
fine_tune_model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])

# Setup data generators for training and validation datasets
train_datagen = ImageDataGenerator(rescale=1./255, rotation_range=20, zoom_range=0.15, width_shift_range=0.2,
                                   height_shift_range=0.2, shear_range=0.15, horizontal_flip=True, fill_mode="nearest")
test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    'path_to_train_data',  # Path to training data
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary')

validation_generator = test_datagen.flow_from_directory(
    'path_to_validation_data',  # Path to validation data
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary')

# Fine-tune the model (train the top layers)
history_fine_tune = fine_tune_model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // validation_generator.batch_size,
    epochs=10  # Train for 10 epochs (adjust as needed)
)

# Load pre-trained model (VGG16) without fine-tuning
pretrained_model = VGG16(weights='imagenet', include_top=False, input_shape=(150, 150, 3))

# Freeze all layers
for layer in pretrained_model.layers:
    layer.trainable = False

# Add custom classifier on top of frozen pre-trained model
x = layers.Flatten()(pretrained_model.output)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(1, activation='sigmoid')(x)  # Binary classification

# Build model
off_the_shelf_model = Model(inputs=pretrained_model.input, outputs=x)

# Compile the off-the-shelf model
off_the_shelf_model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])

# Evaluate the off-the-shelf model without training
off_the_shelf_loss, off_the_shelf_accuracy = off_the_shelf_model.evaluate(validation_generator)

print(f"Off-the-Shelf Pre-Trained Model Accuracy: {off_the_shelf_accuracy * 100:.2f}%")

# Fine-tuned model evaluation
fine_tune_loss, fine_tune_accuracy = fine_tune_model.evaluate(validation_generator)

print(f"Fine-Tuned Model Accuracy: {fine_tune_accuracy * 100:.2f}%")
print(f"Off-the-Shelf Pre-Trained Model Accuracy: {off_the_shelf_accuracy * 100:.2f}%")
# Experiment with different architectures like GRU instead of LSTM in TensorFlow for sentiment analysis.

import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# Load the IMDb dataset
max_words = 10000  # Consider the top 10,000 most frequent words
max_len = 200  # Pad sequences to a maximum length of 200 words

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=max_words)

# Pad sequences to ensure all inputs are of the same length
X_train = pad_sequences(X_train, maxlen=max_len)
X_test = pad_sequences(X_test, maxlen=max_len)

def build_lstm_model():
    model = models.Sequential()
    model.add(layers.Embedding(input_dim=max_words, output_dim=128, input_length=max_len))
    model.add(layers.LSTM(128, return_sequences=False))  # LSTM layer
    model.add(layers.Dense(1, activation='sigmoid'))  # Binary classification (positive/negative)
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

lstm_model = build_lstm_model()

# Train the LSTM model
history_lstm = lstm_model.fit(X_train, y_train, epochs=5, batch_size=64, validation_data=(X_test, y_test), verbose=2)

# Evaluate the LSTM model
lstm_loss, lstm_accuracy = lstm_model.evaluate(X_test, y_test, verbose=0)
print(f"LSTM Model Accuracy: {lstm_accuracy * 100:.2f}%")

def build_gru_model():
    model = models.Sequential()
    model.add(layers.Embedding(input_dim=max_words, output_dim=128, input_length=max_len))
    model.add(layers.GRU(128, return_sequences=False))  # GRU layer
    model.add(layers.Dense(1, activation='sigmoid'))  # Binary classification
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

gru_model = build_gru_model()

# Train the GRU model
history_gru = gru_model.fit(X_train, y_train, epochs=5, batch_size=64, validation_data=(X_test, y_test), verbose=2)

# Evaluate the GRU model
gru_loss, gru_accuracy = gru_model.evaluate(X_test, y_test, verbose=0)
print(f"GRU Model Accuracy: {gru_accuracy * 100:.2f}%")

# Plot the accuracy and loss curves for both models
def plot_learning_curves(history_lstm, history_gru):
    plt.figure(figsize=(12, 5))

    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history_lstm.history['accuracy'], label='LSTM Training Accuracy')
    plt.plot(history_lstm.history['val_accuracy'], label='LSTM Validation Accuracy')
    plt.plot(history_gru.history['accuracy'], label='GRU Training Accuracy')
    plt.plot(history_gru.history['val_accuracy'], label='GRU Validation Accuracy')
    plt.title('Accuracy: LSTM vs GRU')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history_lstm.history['loss'], label='LSTM Training Loss')
    plt.plot(history_lstm.history['val_loss'], label='LSTM Validation Loss')
    plt.plot(history_gru.history['loss'], label='GRU Training Loss')
    plt.plot(history_gru.history['val_loss'], label='GRU Validation Loss')
    plt.title('Loss: LSTM vs GRU')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.show()

# Call the function to plot the learning curves
plot_learning_curves(history_lstm, history_gru)

# Print model comparison
print(f"LSTM Model Accuracy: {lstm_accuracy * 100:.2f}%")
print(f"GRU Model Accuracy: {gru_accuracy * 100:.2f}%")
# Try using the TextBlob library to perform sentiment analysis and compare the results with your model.
# pip install textblob
# python -m textblob.download_corpora



from textblob import TextBlob
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.text import Tokenizer
import numpy as np

# Load the IMDb dataset
max_words = 10000  # Only consider the top 10,000 most frequent words
max_len = 200  # Pad sequences to a maximum length of 200 words

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=max_words)

# Convert IMDb integer sequences back to words for TextBlob
word_index = imdb.get_word_index()
reverse_word_index = {v: k for k, v in word_index.items()}

# Function to decode sequences back to text
def decode_review(text_sequence):
    return ' '.join([reverse_word_index.get(i - 3, '?') for i in text_sequence])

# Decode some test sequences to evaluate with TextBlob
X_test_texts = [decode_review(sequence) for sequence in X_test[:1000]]  # Evaluate 1000 reviews

# Prepare input data for deep learning models (LSTM/GRU)
X_train = pad_sequences(X_train, maxlen=max_len)
X_test = pad_sequences(X_test, maxlen=max_len)

# Use TextBlob for sentiment analysis on the test data
textblob_sentiments = []

for review in X_test_texts:
    blob = TextBlob(review)
    # TextBlob returns polarity: -1 (negative), 1 (positive), 0 (neutral)
    sentiment_score = blob.sentiment.polarity
    # Convert polarity to binary sentiment (similar to LSTM/GRU model)
    sentiment_label = 1 if sentiment_score > 0 else 0  # 1: positive, 0: negative
    textblob_sentiments.append(sentiment_label)

# TextBlob predicted labels
textblob_sentiments = np.array(textblob_sentiments)

# Evaluate TextBlob accuracy
textblob_accuracy = np.mean(textblob_sentiments == y_test[:1000])
print(f"TextBlob Sentiment Analysis Accuracy: {textblob_accuracy * 100:.2f}%")

# Define and train an LSTM model for comparison
def build_lstm_model():
    model = models.Sequential()
    model.add(layers.Embedding(input_dim=max_words, output_dim=128, input_length=max_len))
    model.add(layers.LSTM(128, return_sequences=False))
    model.add(layers.Dense(1, activation='sigmoid'))  # Binary classification (positive/negative)
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

lstm_model = build_lstm_model()

# Train the LSTM model (for simplicity, train on a subset)
history_lstm = lstm_model.fit(X_train, y_train, epochs=3, batch_size=64, validation_data=(X_test, y_test), verbose=2)

# Evaluate LSTM model on the same test data
lstm_loss, lstm_accuracy = lstm_model.evaluate(X_test, y_test, verbose=0)
print(f"LSTM Model Accuracy: {lstm_accuracy * 100:.2f}%")

print(f"TextBlob Sentiment Analysis Accuracy: {textblob_accuracy * 100:.2f}%")
print(f"LSTM Model Accuracy: {lstm_accuracy * 100:.2f}%")


# Import necessary libraries
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Model

# Load the pre-trained VGG16 model, exclude the top layer (include_top=False)
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(150, 150, 3))

# Freeze the base model (i.e., layers are not trainable)
for layer in base_model.layers:
    layer.trainable = False

# Add new custom layers for fine-tuning
x = layers.Flatten()(base_model.output)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.5)(x)  # Add dropout to reduce overfitting
x = layers.Dense(1, activation='sigmoid')(x)  # Binary classification (change to 'softmax' for multi-class)

# Combine base model and custom layers
fine_tune_model = Model(inputs=base_model.input, outputs=x)

# Compile the model with Adam optimizer and binary cross-entropy loss
fine_tune_model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])

# Setup data generators for training and validation datasets
train_datagen = ImageDataGenerator(rescale=1./255, rotation_range=20, zoom_range=0.15, width_shift_range=0.2,
                                   height_shift_range=0.2, shear_range=0.15, horizontal_flip=True, fill_mode="nearest")
test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    'path_to_train_data',  # Path to training data
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary')

validation_generator = test_datagen.flow_from_directory(
    'path_to_validation_data',  # Path to validation data
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary')

# Fine-tune the model (train the top layers)
history_fine_tune = fine_tune_model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // validation_generator.batch_size,
    epochs=10  # Train for 10 epochs (adjust as needed)
)

# Load pre-trained model (VGG16) without fine-tuning
pretrained_model = VGG16(weights='imagenet', include_top=False, input_shape=(150, 150, 3))

# Freeze all layers
for layer in pretrained_model.layers:
    layer.trainable = False

# Add custom classifier on top of frozen pre-trained model
x = layers.Flatten()(pretrained_model.output)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(1, activation='sigmoid')(x)  # Binary classification

# Build model
off_the_shelf_model = Model(inputs=pretrained_model.input, outputs=x)

# Compile the off-the-shelf model
off_the_shelf_model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])

# Evaluate the off-the-shelf model without training
off_the_shelf_loss, off_the_shelf_accuracy = off_the_shelf_model.evaluate(validation_generator)

print(f"Off-the-Shelf Pre-Trained Model Accuracy: {off_the_shelf_accuracy * 100:.2f}%")

# Fine-tuned model evaluation
fine_tune_loss, fine_tune_accuracy = fine_tune_model.evaluate(validation_generator)

print(f"Fine-Tuned Model Accuracy: {fine_tune_accuracy * 100:.2f}%")
print(f"Off-the-Shelf Pre-Trained Model Accuracy: {off_the_shelf_accuracy * 100:.2f}%")
#Experiment with different architectures like GRU instead of LSTM in TensorFlow for sentiment analysis.

from textblob import TextBlob
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.text import Tokenizer
import numpy as np

# Load the IMDb dataset
max_words = 10000  # Only consider the top 10,000 most frequent words
max_len = 200  # Pad sequences to a maximum length of 200 words

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=max_words)

# Convert IMDb integer sequences back to words for TextBlob
word_index = imdb.get_word_index()
reverse_word_index = {v: k for k, v in word_index.items()}

# Function to decode sequences back to text
def decode_review(text_sequence):
    return ' '.join([reverse_word_index.get(i - 3, '?') for i in text_sequence])

# Decode some test sequences to evaluate with TextBlob
X_test_texts = [decode_review(sequence) for sequence in X_test[:1000]]  # Evaluate 1000 reviews

# Prepare input data for deep learning models (LSTM/GRU)
X_train = pad_sequences(X_train, maxlen=max_len)
X_test = pad_sequences(X_test, maxlen=max_len)

# Use TextBlob for sentiment analysis on the test data
textblob_sentiments = []

for review in X_test_texts:
    blob = TextBlob(review)
    # TextBlob returns polarity: -1 (negative), 1 (positive), 0 (neutral)
    sentiment_score = blob.sentiment.polarity
    # Convert polarity to binary sentiment (similar to LSTM/GRU model)
    sentiment_label = 1 if sentiment_score > 0 else 0  # 1: positive, 0: negative
    textblob_sentiments.append(sentiment_label)

# TextBlob predicted labels
textblob_sentiments = np.array(textblob_sentiments)

# Evaluate TextBlob accuracy
textblob_accuracy = np.mean(textblob_sentiments == y_test[:1000])
print(f"TextBlob Sentiment Analysis Accuracy: {textblob_accuracy * 100:.2f}%")

# Define and train an LSTM model for comparison
def build_lstm_model():
    model = models.Sequential()
    model.add(layers.Embedding(input_dim=max_words, output_dim=128, input_length=max_len))
    model.add(layers.LSTM(128, return_sequences=False))
    model.add(layers.Dense(1, activation='sigmoid'))  # Binary classification (positive/negative)
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

lstm_model = build_lstm_model()

# Train the LSTM model (for simplicity, train on a subset)
history_lstm = lstm_model.fit(X_train, y_train, epochs=3, batch_size=64, validation_data=(X_test, y_test), verbose=2)

# Evaluate LSTM model on the same test data
lstm_loss, lstm_accuracy = lstm_model.evaluate(X_test, y_test, verbose=0)
print(f"LSTM Model Accuracy: {lstm_accuracy * 100:.2f}%")

print(f"TextBlob Sentiment Analysis Accuracy: {textblob_accuracy * 100:.2f}%")
print(f"LSTM Model Accuracy: {lstm_accuracy * 100:.2f}%")
#Try using the TextBlob library to perform sentiment analysis and compare the results with your model.

from textblob import TextBlob
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.text import Tokenizer
import numpy as np

# Load the IMDb dataset
max_words = 10000  # Only consider the top 10,000 most frequent words
max_len = 200  # Pad sequences to a maximum length of 200 words

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=max_words)

# Convert IMDb integer sequences back to words for TextBlob
word_index = imdb.get_word_index()
reverse_word_index = {v: k for k, v in word_index.items()}

# Function to decode sequences back to text
def decode_review(text_sequence):
    return ' '.join([reverse_word_index.get(i - 3, '?') for i in text_sequence])

# Decode some test sequences to evaluate with TextBlob
X_test_texts = [decode_review(sequence) for sequence in X_test[:1000]]  # Evaluate 1000 reviews

# Prepare input data for deep learning models (LSTM/GRU)
X_train = pad_sequences(X_train, maxlen=max_len)
X_test = pad_sequences(X_test, maxlen=max_len)

# Use TextBlob for sentiment analysis on the test data
textblob_sentiments = []

for review in X_test_texts:
    blob = TextBlob(review)
    # TextBlob returns polarity: -1 (negative), 1 (positive), 0 (neutral)
    sentiment_score = blob.sentiment.polarity
    # Convert polarity to binary sentiment (similar to LSTM/GRU model)
    sentiment_label = 1 if sentiment_score > 0 else 0  # 1: positive, 0: negative
    textblob_sentiments.append(sentiment_label)

# TextBlob predicted labels
textblob_sentiments = np.array(textblob_sentiments)

# Evaluate TextBlob accuracy
textblob_accuracy = np.mean(textblob_sentiments == y_test[:1000])
print(f"TextBlob Sentiment Analysis Accuracy: {textblob_accuracy * 100:.2f}%")

# Define and train an LSTM model for comparison
def build_lstm_model():
    model = models.Sequential()
    model.add(layers.Embedding(input_dim=max_words, output_dim=128, input_length=max_len))
    model.add(layers.LSTM(128, return_sequences=False))
    model.add(layers.Dense(1, activation='sigmoid'))  # Binary classification (positive/negative)
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

lstm_model = build_lstm_model()

# Train the LSTM model (for simplicity, train on a subset)
history_lstm = lstm_model.fit(X_train, y_train, epochs=3, batch_size=64, validation_data=(X_test, y_test), verbose=2)

# Evaluate LSTM model on the same test data
lstm_loss, lstm_accuracy = lstm_model.evaluate(X_test, y_test, verbose=0)
print(f"LSTM Model Accuracy: {lstm_accuracy * 100:.2f}%")

print(f"TextBlob Sentiment Analysis Accuracy: {textblob_accuracy * 100:.2f}%")
print(f"LSTM Model Accuracy: {lstm_accuracy * 100:.2f}%")
