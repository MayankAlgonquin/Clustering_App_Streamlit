
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np
from sklearn.decomposition import PCA

#Importing relevant libraries for visualization.

#FUnction to plot the heatmap.
def plot_correlation_heatmap(data):
    """
    Plot a correlation heatmap for the given data.
    
    Args:
        data (pandas.DataFrame): The input data.
    """
    plt.figure(figsize=(12, 8))
    sns.heatmap(data.corr(), annot=True, cmap='coolwarm')
    plt.title('Correlation Heatmap', fontsize=16)
    plt.show()

#Plots feature importance.
def plot_feature_importance(model, x):
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    #Gets cluster centerrs
    centers = model.cluster_centers_

    # Take mean importance across clusters 
    importance = centers.mean(axis=0)

    coef_df = pd.DataFrame({
        "Feature": x.columns,
        "Importance": importance
    }).sort_values(by="Importance", ascending=False)

    fig, ax = plt.subplots()
    sns.barplot(x="Importance", y="Feature", data=coef_df, ax=ax)

    plt.title("Feature Importance (KMeans - based on centroids)")
    plt.tight_layout()

    fig.savefig("feature_importance.png")
    
#Plots confusion matrix
def plot_confusion_matrix(y_true, y_pred, classes, normalize=False, title='Confusion Matrix'):
    """
    Plot the confusion matrix for the given true and predicted labels.
    
    Args:
        y_true (numpy.ndarray): Array of true labels.
        y_pred (numpy.ndarray): Array of predicted labels.
        classes (list): List of class labels.
        normalize (bool, optional): Whether to normalize the confusion matrix. Default is False.
        title (str, optional): Title for the plot. Default is 'Confusion Matrix'.
    """
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Actual', fontsize=12)
    plt.title(title, fontsize=16)
    plt.show()
    
# Visualizes cluster PCAs
def plot_clusters(model, X):
    
    
 

    # Convert df to array
    X_values = X.values if hasattr(X, "values") else X

    # Reduce to 2D
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_values)

    # Transform centroids
    centroids_pca = pca.transform(model.cluster_centers_)

    # Plot
    fig, ax = plt.subplots()

    scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=model.labels_)
    ax.scatter(
        centroids_pca[:, 0],
        centroids_pca[:, 1],
        marker='X',
        s=200
    )
    
    legend1 = ax.legend(*scatter.legend_elements(), title="Clusters")
    ax.add_artist(legend1)

    ax.set_title("Cluster Visualization (PCA)")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")

    plt.tight_layout()
    fig.savefig("clusters.png")