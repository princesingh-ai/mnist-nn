from keras.datasets import mnist
import numpy as np

class MNISTDataset:
    def __init__(self):

        (self.x_train, self.y_train), (self.x_test, self.y_test) = mnist.load_data()

        # Normalize
        self.x_train = self.x_train / 255
        self.x_test = self.x_test / 255

        # Flattern
        self.x_train = self.x_train.reshape(-1, 28*28)
        self.x_test = self.x_test.reshape(-1, 28*28)

    def train(self):
        return self.x_train, self.y_train
    
    def test(self):
        return self.x_test, self.y_test