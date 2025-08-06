import numpy as np
import random
import pandas as pd
from sklearn.model_selection import train_test_split
# from matplotlib import pyplot as plt
import copy
import math
import sys

SEED = 1234
class Module():
    def forward(self, X):
        pass

    def backward(self, grad):
        pass

    def update(self, lr):
        pass

    def print(self):
        print(self.__class__.__name__)

class LinearLayer(Module):
    def __init__(self, input_size, output_size, lambda_ = 0):
        self.input_size = input_size
        self.output_size = output_size
        limit = 1/math.sqrt(input_size)
        self.W = np.random.uniform(-limit, limit, size=(input_size, output_size))
        self.b = np.random.uniform(-limit, limit, output_size)
        self.W_update = np.zeros((input_size, output_size))
        self.b_update = np.zeros(output_size)
        self.X = None
        self.grad_W = None
        self.grad_b = None
        self.lambda_ = lambda_

    def forward(self, X):
        self.X = X
        return np.dot(X, self.W) + self.b

    def backward(self, grad):
        # print(grad)
        self.grad_W = np.dot(self.X.T, grad)
        self.grad_b = np.sum(grad, axis=0)
        return np.dot(grad, self.W.T)

    def update(self, lr):
        # print(self.W)
        self.W_update = - lr * self.grad_W - 2*self.lambda_ * self.W
        self.b_update = - lr * self.grad_b - 2*self.lambda_ * self.b
        self.W += self.W_update
        self.b += self.b_update
        # print(self.W)
        # print(self.b)

class ReLU(Module):
    def __init__(self):
        self.X = None

    def forward(self, X):
        self.X = X
        return np.maximum(X, 0)

    def backward(self, grad):
        return grad * (self.X > 0)
    def update(self, lr):
        pass

class Sigmoid(Module):
    def __init__(self):
        self.y_hat = None

    def forward(self, X):
        sig = 1 / (1 + np.exp(-X))
        # print(sig)
        sig = np.minimum(sig, 0.9999)  # Set upper bound
        sig = np.maximum(sig, 0.0001)
        self.y_hat = sig
        return sig
    

    def backward(self, grad):
        return np.dot(grad, (1 - self.y_hat) * self.y_hat)
    
    def update(self, lr):
        pass
    

class CrossEntropyLoss(Module):
    def __init__(self):
        self.y = None
        self.y_hat = None

    def forward(self, y, y_hat):
        self.y = y
        self.y_hat = y_hat
        # print(np.where(y_hat == 0))
        return -np.sum(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat)) / len(y)

    def backward(self):
        return (self.y_hat - self.y) / (self.y_hat * (1 - self.y_hat))
    
    def update(self, lr):
        pass
    
class Network(Module):
    def __init__(self, input_size, hidden_size, output_size, hidden_layers=1):
        self.input_size = input_size
        self.moduleList = []
        self.hl = hidden_layers
        self.hd = hidden_size
        for i in range(hidden_layers):
            self.moduleList.append(LinearLayer(input_size, hidden_size, 1e-4))
            self.moduleList.append(ReLU())
            input_size = hidden_size
        self.moduleList.append(LinearLayer(hidden_size, output_size, 1e-4))
        self.moduleList.append(Sigmoid())
        self.loss = CrossEntropyLoss()

    def forward(self, X):
        for module in self.moduleList:
            X = module.forward(X)
            # module.print()
        return X

    def backward(self):
        grad = self.loss.backward()
        for module in reversed(self.moduleList):
            # print(grad.shape)
            # print(grad)
            # module.print()
            grad = module.backward(grad)

    def update(self, lr):
        for module in self.moduleList:
            module.update(lr)
        
    def fit(self, X_train, y_train, lr, epochs, es_n, es_m):
        random.seed(SEED)
        loss_list = []
        BATCH_SIZE = 1
        self.best_loss = 1
        self.best_model = None
        self.best_epoch = 0
        prev_best_loss = 1
        k = 0
        for epoch in range(epochs):
            sample = random.sample(range(len(X_train)), BATCH_SIZE)
            x_sample = X_train[sample]
            y_hat = self.forward(x_sample)
            # print(y_hat)
            # print(y)
            loss = self.loss.forward(y_train[sample], y_hat)
            self.backward()
            self.update(lr)
            y_hat = self.forward(X_train)
            loss = self.loss.forward(y_train, y_hat)
            y_hat = y_hat.reshape(-1)
            # print(np.round(y_hat) != y_train)
            missclassification_rate = np.sum(np.round(y_hat) != y_train)/len(y_train)
            loss_list.append(loss)
            if missclassification_rate < self.best_loss:
                self.best_loss = missclassification_rate
                self.best_epoch = epoch
            if epoch % es_n == 0:
                print(f'{lr},{self.hl},{self.hd},{self.best_loss},{self.best_epoch},{prev_best_loss}')
                # print(k)
                if k == es_m:
                    break
                if self.best_loss < prev_best_loss:
                    prev_best_loss = self.best_loss
                    k = 0
                else:
                    k += 1
                        

            # print(f'Epoch {epoch}, Missclassification Rate: {missclassification_rate}')
        return loss_list
            
    def predict(self, X):
        return self.forward(X) > 0.5
    
def standardize_and_normalize(X_train, X_test):
    max = np.max(X_train, axis=0)
    min = np.min(X_train, axis=0)
    X_train = (X_train - min) / (max - min)
    X_test = (X_test - min) / (max - min)
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std
    return X_train, X_test

dataset = pd.read_csv('spambase.data', header=None,) 
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values 

#standardize the data


#change type of X to float32
# X = X.astype(np.float32)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

#standardize the data
X_train, X_test = standardize_and_normalize(X_train, X_test)
# print(X_train)
lr = float(sys.argv[1])
hl = int(sys.argv[2])
hd = int(sys.argv[3])
epochs = int(sys.argv[4])
# print(X_train.shape)
# lr_list = [0.0005]
# fig, ax = plt.subplots()
# for lr in lr_list:
nn = Network(X_train.shape[1], hd, 1, hl)
loss_list = nn.fit(X_train, y_train, lr, epochs, 1000, 3)
# ax.plot(np.arange(1000),loss_list, label=f'Learning Rate: {lr}')
predictions = nn.predict(X_test)
predictions = predictions.reshape(-1)
test_missclassification_rate = np.sum(predictions != y_test)/len(y_test)
print(f'{lr},{hl},{hd},{nn.best_loss},{nn.best_epoch},{test_missclassification_rate}')
# ax.legend()
# plt.show()
# nn = Network(X_train.shape[1], 100, 1, 2)
# nn.fit(X_train, y_train, 0.07, 10000)
# predictions = nn.best_model.predict(X_test)
# missclassification_rate = np.sum(predictions != y_test)/len(y_test)
# print(f'Missclassification Rate: {missclassification_rate/len(X_test)}')
