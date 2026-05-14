from sklearn.decomposition import PCA

def pca_reduce(X, n_components=12):
    max_components = min(X.shape[0], X.shape[1])
    n_components = min(n_components, max_components)
    pca = PCA(n_components=n_components)
    return pca.fit_transform(X)
