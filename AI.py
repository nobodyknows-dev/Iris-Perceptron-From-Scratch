import numpy as np

class AI:
    def __init__(self, dataset):
        self.weights = np.array([0.1, 0.1, 0.1, 0.1])
        self.bias = 0.1
        self.lr = 0.1
        self.dataset = dataset
        self.correct = 0

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))
    
    def sigmoid_derivative(self, z):
        s = self.sigmoid(z)
        return s * (1 - s)

    def train(self):
        print("Training : ", end="")
        for i in range(5000):
            for data in self.dataset:
                z = np.dot(data[:4], self.weights) + self.bias
                pred = self.sigmoid(z)
                expect = data[4]
                error = expect - pred

                delta = error * self.sigmoid_derivative(z)

                self.weights += np.array(data[:4]) * delta * self.lr
                self.bias += delta * self.lr

            if i % 999 == 0:
                print("|", end='')
            elif i % 99 == 0:
                print("-", end='')

    def test(self):
        self.correct = 0
        for data in self.dataset:
            z = np.dot(data[:4], self.weights) + self.bias
            pred = self.sigmoid(z)
            expect = data[4]

            pred = 1 if pred > 0.5 else 0

            if expect == pred:
                self.correct += 1

        print()
        print(f"Accuracy : {(self.correct / 150) * 100}%")

data = []
with open("iris.data", "r") as file:
    for line in file:
        line = line.strip()
        if not line: # Not line = Empty lines
            continue
            
        parts = line.split(",")
        
        features = [float(x) for x in parts[:4]]
        label = 1 if parts[4] == "Iris-setosa" else 0
        
        data.append(features + [label])

working_ai = AI(data)
working_ai.test()
working_ai.train()
working_ai.test()