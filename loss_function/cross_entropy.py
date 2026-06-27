import numpy as np

class CrossEntropyLoss:
    def __init__(self):
        self.probabilities = None     # Softmax o/p
        self.labels = None            # Truth Labels (y_train)

    def forward(self, logits, labels):
        exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        softmax = exp / np.sum(exp, axis=1, keepdims=True)

        self.labels = labels
        self.probabilities = softmax

        m = logits.shape[0]

        correct_prob = softmax[np.arange(m), labels]
        loss = -np.mean(np.log(correct_prob))

        return loss
    
    def backward(self):

        # create one-hot encoding
        m = self.probabilities.shape[0]

        y = np.zeros_like(self.probabilities)  # zeros_like() -> out : ndarray (Array of zeros with the same shape and type as a.)

        # backward pass
        y[np.arange(m), self.labels] = 1

        dz = self.probabilities - y
        dz /= m

        return dz


