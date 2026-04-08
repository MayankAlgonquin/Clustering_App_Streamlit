import pandas as pd

def load_and_clean_data(data_path):
    # Load dataset
    df = pd.read_csv(data_path)

    df = df[['Age', 'Annual_Income', 'Spending_Score']]

    return df