import numpy as np

class Dense:
    def __init__(self, input_size, output_size):
        self.w = np.random.randn(input_size, output_size) * 0.01
        self.b = np.zeros((1, output_size))

        self.x = None

    def forward(self, x):
        self.x = x
        return np.dot(x, self.w) + self.b
    
    def backward(self, dz, learning_rate=0.01):
        dw = np.dot(self.x.T, dz)
        db = np.sum(dz, axis=0, keepdims=True)
        dx = np.dot(dz, self.w.T)

        self.dw = dw
        self.db = db

        self.w -= learning_rate * dw
        self.b -= learning_rate * db

        return dx
    
