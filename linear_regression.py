import sys
import numpy as np

class LinearRegression() :

    def __init__(self, learning_rate, iterations) :
        self.learning_rate = learning_rate
        self.iterations = iterations

    def fit(self, X, Y) :
        self.X = np.asarray(X, dtype=float)
        self.Y = np.asarray(Y, dtype=float).ravel()

        if self.X.ndim == 1:
            self.X = self.X.reshape(-1, 1)

        self.m, self.n = self.X.shape
        self.W = np.zeros(self.n)
        self.b = 0.0

        for i in range(self.iterations) :
            self.update_weights()

        return self

    def update_weights(self):
        Y_pred = self.predict(self.X)
        error = self.Y - Y_pred

        dW = -np.dot(self.X.T, error) / self.m
        db = -np.sum(error) / self.m

        self.W = self.W - self.learning_rate * dW
        self.b = self.b - self.learning_rate * db

        return self

    def predict(self, X) :
        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        return np.dot(X, self.W) + self.b


exec(sys.stdin.read())