#Importing functions from different modules. 
#This file is the data pipeline to ingest a dataset, prepare the data, train and evaluate the model.

from src.data.make_dataset import load_and_clean_data
from src.visualization.visualize import plot_correlation_heatmap, plot_feature_importance, plot_confusion_matrix
from src.features.build_features import create_dummy_vars
from src.models.train_model import train_cluster
from src.models.predict_model import evaluate_cluster
from src.visualization.visualize import plot_clusters
import logging
import os

import os
import os

os.makedirs('data/processed', exist_ok=True)
os.makedirs('models', exist_ok=True)

#Implementing logger to track the main pipeline.
logging.basicConfig(
    level=os.environ.get("LOGLEVEL", "DEBUG"),
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


if __name__ == "__main__":
    
    try:
        # Load data
        data_path = "/Users/mayankarora/Documents/BISI /Term 2/Clustering App Final/data/raw/mall_customers.csv"
        df = load_and_clean_data(data_path)
        logger.info("Data loaded successfully")
    except FileNotFoundError:
        logger.error("File not found. Please enter a valid file.")
        
    except Exception as e:
        logger.exception(f"Error while loading data: {e}")

    #Trains model
    try:
        model, X, labels = train_cluster(df)
        logger.info("Model trained successfully")
    except Exception as e:
        logger.exception(f"Error during model training: {e}")

    # Evaluate clustering
    try:
        sil_score, inertia = evaluate_cluster(model, X, labels)
        plot_feature_importance(model, X)
        plot_clusters(model, X)
        logger.info("Model evaluated successfully")
    except Exception as e:
        logger.exception(f"Error during evaluation: {e}")
        
    #Prints evaluation statistics
    print(f"Silhouette Score: {sil_score}")
    print(f"Inertia: {inertia}")
