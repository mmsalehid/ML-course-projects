import matplotlib.pyplot as plt
import numpy as np
SEED = 9375
class KMeansClustering:
    def __init__(self, n_clusters):
        self.n_clusters = n_clusters

    def initialize_randomly(self, X):
        random_indicies = np.random.choice(len(X), self.n_clusters, replace=False)
        self.centers = X[random_indicies]

    def initialize_manually(self, X):
        X_sorted = np.sort(X, axis=0)
        indices = np.linspace(0, len(X_sorted)-1, self.n_clusters, dtype=int)
        # print(indices)
        self.centers = X_sorted[indices]

    def fit(self, X, initialize='random'):
        if initialize == 'random':
            self.initialize_randomly(X)
        elif initialize == 'gray_scale':
            self.initialize_manually(X)
        else:
            raise ValueError("initialize must be 'random' or 'gray_scale'")
        distance = np.zeros((self.n_clusters, len(X)))
        k = 0
        while True:
            for i in range(self.n_clusters):
                distance[i] = np.linalg.norm(self.centers[i] - X, axis=1)
            clusters = np.argmin(distance, axis=0)
            new_centers = np.array([X[clusters == i].mean(axis=0) for i in range(self.n_clusters)])
            k += 1
            # print(f"iteration {k}")
            if np.all(new_centers == self.centers):
                break
            self.centers = new_centers
        error = self.calculate_MSE_error(X, clusters)
        return clusters, error, k
    
    def calculate_MSE_error(self, X, clusters):
        error = 0
        for i in range(self.n_clusters):
            error += np.linalg.norm(X[clusters == i] - self.centers[i])
        return error/len(X)

# picture address 
X = plt.imread('test-img2.png')

print(X.shape)
X_reshaped = X.reshape(X.shape[0] * X.shape[1], X.shape[2])
print(X_reshaped.shape)
np.random.seed(SEED)
hp = [2,3,10,20,40]
for i in hp:
    kmeans = KMeansClustering(i)
    for j in range(2):
        clusters, error, iters = kmeans.fit(X_reshaped)
        print(f"Clusters: {i}, Error: {error}, Iterations: {iters}")
        plt.imsave( f'output-{i}-random{j}.png',kmeans.centers[clusters].reshape(X.shape))
    clusters, error, iters = kmeans.fit(X_reshaped, initialize='gray_scale')
    print(f"Clusters: {i}, Error: {error}, Iterations: {iters}")
    plt.imsave( f'output-{i}-manual.png',kmeans.centers[clusters].reshape(X.shape))


