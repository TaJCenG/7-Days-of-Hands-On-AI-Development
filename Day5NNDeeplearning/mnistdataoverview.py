import matplotlib.pyplot as plt
from tensorflow import keras
from keras.datasets import mnist

(X_train, y_train) = mnist.load_data()
plt.imshow(X_train[0], cmap='gray')
plt.title('Label: {}'.format(y_train[0]))  
plt.show()