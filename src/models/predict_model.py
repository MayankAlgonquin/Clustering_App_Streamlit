# Import accuracy score
from sklearn.metrics import accuracy_score, confusion_matrix

# # Function to predict and evaluate
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

from sklearn.metrics import silhouette_score

def evaluate_cluster(model, X, labels):
    # Silhouette Score
    sil_score = silhouette_score(X, labels)
    
    # Inertia (within-cluster sum of squares)
    inertia = model.inertia_
    
    return sil_score, inertia