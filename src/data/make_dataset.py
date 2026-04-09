#Importing pandas library for data processing
import pandas as pd

#Loading and cleaning the dataset.
def load_and_clean_data(data_path):
    # Load dataset
    df = pd.read_csv(data_path)
    #Reatining only relevant attributes
    df = df[['Age', 'Annual_Income', 'Spending_Score']]

    return df