# from setuptools import find_packages, setup


# setup(
#     name='src',
#     packages=find_packages(),
#     version='0.1.0',
#     description='Credit Risk Model code structuring',
#     author='Swapnil Kangralkar',
#     license='',
# )

from src.data.make_dataset import load_and_clean_data
from src.visualization.visualize import plot_correlation_heatmap, plot_feature_importance, plot_confusion_matrix
from src.features.build_features import create_dummy_vars
from src.models.train_model import train_cluster
from src.models.predict_model import evaluate_cluster

import os
import os

os.makedirs('data/processed', exist_ok=True)
os.makedirs('models', exist_ok=True)


if __name__ == "__main__":
    # Load data
    data_path = "/Users/mayankarora/Documents/BISI /Term 2/Clustering App Final/data/raw/mall_customers.csv"
    df = load_and_clean_data(data_path)
    
    model, X, labels = train_cluster(df)

    # Evaluate clustering
    sil_score, inertia = evaluate_cluster(model, X, labels)

    print(f"Silhouette Score: {sil_score}")
    print(f"Inertia: {inertia}")
