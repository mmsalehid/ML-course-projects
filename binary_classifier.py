from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler 
from sklearn.linear_model import LogisticRegression
import numpy as np
from matplotlib import pyplot as plt 
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score

class LogisticRegressionNumpy:
    def __init__(self, learning_rate, max_iter):
        self.learning_rate = learning_rate
        self.max_iter = max_iter

    def cost_function(self, predictions, Y):
        m = len(Y)
        #logistic regression cost function
        cost = -(1/m) * np.sum(Y * np.log(predictions) + (1 - Y) * np.log(1 - predictions))
        return cost

    def predict(self,X):
        #esimator function for logistic regression
        return 1 / (1 + np.exp(-np.dot(X, self.weight)))

    def update_weights(self, X, Y, predictions, learning_rate):
        m = len(Y)
        #stochastic gradient descent for logistic regression cost function
        sgd = (1/m) * np.dot(X.T, (predictions - Y))
        return self.weight - learning_rate * sgd 

    def fit(self, X, Y): #training the model
        self.weight = np.array([0.0] * X.shape[1])
        costs = []
        for i in range(self.max_iter):
            predictions = self.predict(X)
            self.weight = self.update_weights(X, Y, predictions, self.learning_rate)
            cost = self.cost_function(predictions, Y)
            # print(f'Iteration: {i}, Cost: {cost}')
            costs.append(cost)
        return costs


class KNNNumpy:
    def __init__(self, n_neighbors):
        self.k_neighbors = n_neighbors

    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train
    
    def predict(self, X_test):
        y_pred = []
        for x in X_test:
            distances = []
            for i in range(len(self.X_train)):
                distance = np.sqrt(np.sum(np.square(x - self.X_train[i])))
                distances.append((distance, self.y_train[i]))
            distances = sorted(distances)
            k_nearest = distances[:self.k_neighbors]
            # If there are multiple points at the kth distance(case of tie), I consider all of them
            only_distances = [distance for distance, label in distances]
            count_of_k = only_distances.count(only_distances[self.k_neighbors])
            if count_of_k > 1:
                i = self.k_neighbors + 1
                while only_distances[self.k_neighbors] == only_distances[i]:
                    k_nearest.append(distances[i])
                    i += 1
            k_nearest_labels = [label for distance, label in k_nearest]
            count_of_pos = k_nearest_labels.count(0)
            #case of tie is handled by choosing positive class
            if count_of_pos >= self.k_neighbors / 2:
                y_pred.append(1)
            else:  
                y_pred.append(0)
        return y_pred

# Load the dataset
def k_fold_cross_validation(modelClass, X_train, y_train, k):
    model = modelClass(n_neighbors=k)
    n = len(X_train)
    k = 5
    fold_size = n // k
    accuracies = []
    # Split the data into k folds and choose one fold as test data and the rest as training data
    for i in range(k):
        X_train_fold = np.concatenate([X_train[:i * fold_size], X_train[(i + 1) * fold_size:]])
        X_test_fold = X_train[i * fold_size:(i + 1) * fold_size]
        y_train_fold = np.concatenate([y_train[:i * fold_size], y_train[(i + 1) * fold_size:]])
        y_test_fold = y_train[i * fold_size:(i + 1) * fold_size]
        model.fit(X_train_fold, y_train_fold)
        y_pred = model.predict(X_test_fold)
        accuracy = accuracy_score(y_test_fold, y_pred)
        accuracies.append(accuracy)
    return np.mean(accuracies)


def calculate_misclassification_rate(y_test, y_pred):
    false_positives_rate = np.sum((y_pred == 0) & (y_test == 1)) / np.sum(y_test == 1)
    true_positive_rate =np.sum((y_pred == 0) & (y_test == 0)) / np.sum(y_test == 0)
    misclassification_rate = np.sum(y_pred != y_test) / len(y_test)
    return misclassification_rate, false_positives_rate, true_positive_rate

def plot_learning_curve(classifer_name, x_train, y_train):
    learning_rates = [0.01, 0.03, 0.05, 0.08, 0.1, 0.2]
    max_iter = 100
    fig, ax = plt.subplots()
    fig.suptitle(f'Learning Curve for {classifer_name}')
    plt_x = range(0,max_iter)
    for i, learning_rate in enumerate(learning_rates):
        model = LogisticRegressionNumpy(learning_rate, max_iter)
        costs = model.fit(x_train, y_train)
        ax.plot(plt_x, costs, label=f'Learning Rate: {learning_rate}')
    fig.legend()
    fig.savefig(f'learning_curve_{classifer_name}.png')
   

def plot_roc_curves(classifer_name, x_test, y_test, prob_pred):
    true_positive_rate = []
    false_positives_rate = []
    min_mcr = float('inf')
    min_idx = 0
    best_threshold = 0
    for i,threshold in enumerate(prob_pred):
        y_pred = prob_pred > threshold
        mcr, fpr, tpr = calculate_misclassification_rate(y_test, y_pred)
        true_positive_rate.append(tpr)
        false_positives_rate.append(fpr)
        if mcr < min_mcr:
            min_mcr = mcr
            min_idx = i
            best_threshold = threshold
    print(classifer_name, ': ' , min_mcr)
    fig,ax = plt.subplots()
    fig.suptitle(f'ROC Curve for {classifer_name}')
    ax.scatter(false_positives_rate, true_positive_rate)
    ax.annotate("{0:0.2f}".format(best_threshold), (false_positives_rate[min_idx], true_positive_rate[min_idx]))
    ax.scatter(false_positives_rate[min_idx], true_positive_rate[min_idx], color='red')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_xlim(-0.1,1)
    ax.set_ylim(0,1.1)
    ax.spines[['right', 'top']].set_visible(False)
    fig.savefig(f'roc_curve_{classifer_name}.png')
    return best_threshold

data = load_breast_cancer()

# Access the features and target

X = data.data
y = data.target
print(np.sum(y == 0))
# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Separate the test and train data
train_data = (X_train, y_train)
test_data = (X_test, y_test)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)
Xbar_train = np.c_[np.ones(X_train.shape[0]), X_train]
Xbar_test = np.c_[np.ones(X_test.shape[0]), X_test]
plot_learning_curve('Implemented Logistic Regression', Xbar_train, y_train)
customLR = LogisticRegressionNumpy(0.1, 100)
customLR.fit(Xbar_train, y_train)
sklLR = LogisticRegression(max_iter=100)
sklLR.fit(X_train, y_train)
prob_pred_custom = customLR.predict(Xbar_test)
prob_pred_skl = sklLR.predict_proba(X_test)[:,1]
threshold_np = plot_roc_curves('Implemented Logistic Regression', Xbar_test, y_test, prob_pred_custom)
threshold_sk = plot_roc_curves('Sklearn Logistic Regression', X_test, y_test, prob_pred_skl)
print('Accuracy for implemented logistic regression: ', accuracy_score(y_test, prob_pred_custom > threshold_np))
print('Accuracy for sklearn logistic regression: ', accuracy_score(y_test, prob_pred_skl > threshold_sk))
print('F1 Score for implemented logistic regression: ', f1_score(y_test, prob_pred_custom > threshold_np))
print('F1 Score for sklearn logistic regression: ', f1_score(y_test, prob_pred_skl > threshold_sk))


n_neighbors = [1,3,5,7,9]
max_sc_acc = 0
best_sc_k = 0
max_np_acc = 0
best_np_k = 0
for x in n_neighbors:
    acc = k_fold_cross_validation(KNNNumpy, X_train, y_train, x)
    if acc > max_np_acc:
        max_np_acc = acc
        best_np_k = x
    acc = k_fold_cross_validation(KNeighborsClassifier, X_train, y_train, x)
    if acc > max_sc_acc:
        max_sc_acc = acc
        best_sc_k = x

print('Best K for numpy: ', best_np_k)
print('Best K for sklearn: ', best_sc_k)
model = KNNNumpy(best_np_k)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print('Accuracy for implemented knn model: ', accuracy_score(y_test, y_pred))
print('F1 Score for implemented knn model: ', f1_score(y_test, y_pred))
model = KNeighborsClassifier(best_sc_k)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print('Accuracy for sklearn knn model: ', accuracy_score(y_test, y_pred))
print('F1 Score for sklearn knn model: ', f1_score(y_test, y_pred))

