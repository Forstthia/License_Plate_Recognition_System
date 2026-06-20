import numpy as np

class GaussianNaiveBayes:
    def __init__(self):
        self.classes = []
        self.mean = {}
        self.var = {}
        self.priors = {}

    def fit(self, X, y):
        """训练：计算每个类别的均值 \mu 和方差 \sigma^2"""
        self.classes = np.unique(y)
        for c in self.classes:
            X_c = X[y == c]
            self.mean[c] = np.mean(X_c, axis=0)
            self.var[c] = np.var(X_c, axis=0) + 1e-9 # 加小正数防止方差为0
            self.priors[c] = X_c.shape[0] / float(X.shape[0])

    def save_model(self, path):
        np.savez(path, classes=self.classes, mean=self.mean, var=self.var, priors=self.priors)

    def load_model(self, path):
        data = np.load(path, allow_pickle=True)
        self.classes = data['classes']
        self.mean = data['mean'].item()
        self.var = data['var'].item()
        self.priors = data['priors'].item()

    def predict(self, x):
        """预测：计算后验概率并取最大值"""
        posteriors = []
        for c in self.classes:
            prior = np.log(self.priors[c])
            # 高斯对数概率密度函数
            posterior = -0.5 * np.sum(np.log(2. * np.pi * self.var[c])) 
            posterior -= 0.5 * np.sum(((x - self.mean[c]) ** 2) / self.var[c])
            posteriors.append(prior + posterior)
        return self.classes[np.argmax(posteriors)]