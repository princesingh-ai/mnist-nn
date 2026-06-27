import numpy as np

class ReLU:
    def __init__(self):
        self.x = None

    def forward(self, x):
        self.x = x
        return np.maximum(0, x)
    
    def backward(self, gradient):
        return gradient * (self.x > 0)