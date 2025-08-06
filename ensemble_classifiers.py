from ucimlrepo import fetch_ucirepo 
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# Base class for ensemble classifiers
class ensembleClassifer():
    def __init__(self, num_predictors):
        self.num_predictors = num_predictors
    def fit(self, X_train, y_train):
        pass
    def test_error(self, X_test, y_test):
        pass

# Bagging classifier
class Bagging(ensembleClassifer):
    def __init__(self, num_predictors):
        super().__init__(num_predictors)
        self.models = []

    def fit(self, X_train, y_train):
        sample_sets = self.generate_n_set_of_samples(self.num_predictors)
        dt_classifier = DecisionTreeClassifier()

        # Train a new model on each set of samples
        self.models = [dt_classifier.fit(X_train[set], y_train[set]) for set in sample_sets]
    
    def test_error(self, X_test, y_test):
        # Evaluate the models on the test set
        count = np.zeros(len(X_test))
        err = 0
        for model in self.models:
            count += model.predict(X_test)
        for i,x in enumerate(count):
            if x/len(self.models) > 0.5:
                if y_test[i] == 0:
                    err += 1
            else:
                if y_test[i] == 1:
                    err += 1
        return err/len(X_test)

    # function for generating samples for bagging
    def generate_n_set_of_samples(self,n):
        return [random.choices(range(0, len(X_train)), k=len(X_train)) for _ in range(n)]


class DecisionStump:
    def __init__(self, feature, threshold, error):
        self.feature = feature
        self.threshold = threshold
        self.error = error

    def predict(self, X):
        return X[:,self.feature] > self.threshold
    
#AdaBoost classifer class that contains both decision stump and decision tree versions
class AdaboostClassifier(ensembleClassifer):
    def __init__(self, num_predictors):
        super().__init__(num_predictors)
        self.models = []
        self.alphas = []

    # fit function for decision stump
    def fit_decision_stump(self, X_train, y_train):
        weights = np.array([1/len(X_train)for _ in range(len(X_train))]) 
        for i in range(self.num_predictors):
            model = self.find_best_decision_stump(weights, X_train, y_train)
            self.models.append(model)
            error = model.error
            alpha = 0.5 * np.log((1-error)/error)
            self.alphas.append(alpha)
            predictions = model.predict(X_train)
            weights = self.__update_weights(weights, predictions, y_train, error)
            weights = weights/np.sum(weights)

    # use two sets of random sampling between features and thresholds
    def find_best_decision_stump(self,weights, X_train, y_train):
        # sample 5 random features
        K=3
        selected_feature = random.sample(range(0, len(X_train[0])), K)
        total_min_error = 1
        min_err_feat = 0
        min_err_threshold = 0
        total_max_error = 0
        max_err_feat = 0
        max_err_threshold = 0
        for feature in selected_feature:
            # sort the feature
            x_f = X_train[:, feature]
            sorted_x_indices = np.argsort(x_f)
            x_f_new = x_f[sorted_x_indices]
            weights_new = weights[sorted_x_indices]
            y_train_new = y_train[sorted_x_indices]
            # calculate the threshold
            thresholds = (x_f_new[1:] + x_f_new[:-1]) / 2
            rd_id = random.sample(range(0, len(thresholds)), 5)
            thresholds = thresholds[rd_id]
            # calculate the error
            errors = [self.calculate_decision_stump_error(x_f_new, y_train_new, weights_new, threshold) for threshold in thresholds]
            # find the threshold with the lowest error
            for t in thresholds:
                errors.append(self.calculate_decision_stump_error(x_f_new, y_train_new, weights_new, t))
            min_error = min(errors)
            max_error = max(errors)
            if max_error > total_max_error:
                total_max_error = max_error
                max_err_feat = feature
                max_err_threshold = thresholds[errors.index(max_error)]
            if min_error < total_min_error:
                total_min_error = min_error
                min_err_feat = feature
                min_err_threshold = thresholds[errors.index(min_error)]
        if total_min_error < 1-total_max_error:
            return DecisionStump(min_err_feat, min_err_threshold, total_min_error)
        else:
            return DecisionStump(max_err_feat, max_err_threshold, total_max_error)

    def calculate_decision_stump_error(self,x_f, y, weights, threshold):
        # calculate the error
        predictions = x_f > threshold
        #calculate miss classified points using numpy
        miss_classified = predictions != y
        error = np.sum(weights, where=miss_classified)
        return error
    
    # fit function for decision tree
    def fit_decision_tree(self, X_train, y_train):
        weights = [1/len(X_train) for _ in range(len(X_train))]
        for i in range(self.num_predictors):
            dt_classifier = DecisionTreeClassifier(max_leaf_nodes=10)
            dt_classifier.fit(X_train, y_train, sample_weight=weights)
            self.models.append(dt_classifier)
            predictions = dt_classifier.predict(X_train)
            error = 0
            for i in range(len(predictions)):
                if predictions[i] != y_train[i]:
                    error += weights[i]
            alpha = 0.5 * np.log((1-error)/error)
            self.alphas.append(alpha)
            weights = self.__update_weights(weights, predictions, y_train, error)
            weights = weights/np.sum(weights)

    def test_error(self, X_test, y_test):
        est = np.zeros(len(X_test))
        err = 0
        for j,model in enumerate(self.models):
            est += self.alphas[j]*(model.predict(X_test)*2-1)
        predictions = est > 0
        err = (predictions != y_test).sum()
        return err/len(X_test)
    
    def __update_weights(self, weight, y_pred, y_true, error):
        return weight / np.where(y_pred == y_true, (2 * (1 - error)), (2 * error))

def scikit_decision_tree():
    # Define the parameter grid
    param_grid = {'max_leaf_nodes': range(2, 401)}

    # Create a decision tree classifier
    dt_classifier = DecisionTreeClassifier()

    # Perform grid search using cross-validation
    grid_search = GridSearchCV(estimator=dt_classifier, param_grid=param_grid, cv=5, return_train_score=True)

    grid_search.fit(X_train, y_train)

    # Evaluate the model on the test set
    mean_train_score = grid_search.cv_results_['mean_test_score']
    mean_train_error = 1-mean_train_score
    best_dt_classifier = grid_search.best_estimator_
    params = grid_search.cv_results_['param_max_leaf_nodes']
    test_score = best_dt_classifier.score(X_test, y_test)
    return 1-test_score, mean_train_error, params

SEED = 6399
random.seed(SEED)
dataset = pd.read_csv('spambase.data', header=None) 
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values  

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=SEED)


bagging_test_errors = []
adaboost_decision_stump_test_errors = []
adaboost_decision_tree_test_errors = []
random_forest_test_errors = []
for i in range(50,2501,50):
    print(i)
    baggingClassifier = Bagging(i)
    baggingClassifier.fit(X_train, y_train)
    bagging_test_errors.append(baggingClassifier.test_error(X_test, y_test))
    print('bagging {}: {}'.format(i, bagging_test_errors[-1]))
    adaboost_decision_stump = AdaboostClassifier(i)
    adaboost_decision_stump.fit_decision_stump(X_train, y_train)
    adaboost_decision_stump_test_errors.append(adaboost_decision_stump.test_error(X_test, y_test))
    print('adaboost decision stump {}: {}'.format(i, adaboost_decision_stump_test_errors[-1]))
    adaboost_decision_tree = AdaboostClassifier(i)
    adaboost_decision_tree.fit_decision_tree(X_train, y_train)
    adaboost_decision_tree_test_errors.append(adaboost_decision_tree.test_error(X_test, y_test))
    print('adaboost decision tree {}: {}'.format(i, adaboost_decision_tree_test_errors[-1]))
    random_forest = RandomForestClassifier(n_estimators=i, random_state=SEED)
    random_forest.fit(X_train, y_train)
    random_forest_test_errors.append(1-random_forest.score(X_test, y_test))
    print('random forest {}: {}'.format(i, random_forest_test_errors[-1]))

decision_tree_test_error, cv_errors, params = scikit_decision_tree()

fig1, ax1 = plt.subplots()
ax1.plot(params, cv_errors, label='Decision Tree')
ax1.set(xlabel='Number of maximum leaf nodes', ylabel='CV error',
    title='CV error vs Number of leaf nodes')

fig, ax = plt.subplots()
ax.plot(range(50,2501,50), bagging_test_errors, label='Bagging')
ax.plot(range(50,2501,50), adaboost_decision_stump_test_errors, label='Adaboost Decision Stump')
ax.plot(range(50,2501,50), adaboost_decision_tree_test_errors, label='Adaboost Decision Tree')
ax.plot(range(50,2501,50), random_forest_test_errors, label='Random Forest')
ax.plot(range(50,2501,50), [decision_tree_test_error]*50, label='Decision Tree')
ax.set(xlabel='Number of predictors', ylabel='Test error',
    title='Test error vs Number of predictors')
ax.grid()
ax.legend()
plt.show()






    




