from layers.dense import Dense
from layers.relu import ReLU

class NeuralNetwork:
    def __init__(self):
        # initialize objects
        self.fc1 = Dense(784, 128)
        self.relu = ReLU()
        self.fc2 = Dense(128, 10)

    def forward(self, x):
        x = self.fc1.forward(x)
        x = self.relu.forward(x)
        x = self.fc2.forward(x)

        return x
    
    def backward(self, grad):
        grad = self.fc2.backward(grad)
        grad = self.relu.backward(grad)
        grad = self.fc1.backward(grad)

        return grad
    