from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
import pickle
from sklearn.cluster import KMeans


# Function to train the model
def train_cluster(df):
    kmodel = KMeans(n_clusters=6).fit(df[['Annual_Income','Spending_Score','Age']])
    labels = kmodel.fit_predict(df)
    with open('models/kmodel.pkl', 'wb') as f:
        pickle.dump(kmodel, f)
    return kmodel, df, labels
