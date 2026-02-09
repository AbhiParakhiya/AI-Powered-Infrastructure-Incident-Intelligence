import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import pickle
import os

class AnomalyDetector:
    def __init__(self, contamination=0.05):
        self.model = IsolationForest(contamination=contamination, random_state=42)
        self.features = ['cpu_usage', 'memory_usage'] # Simplify to raw features for easier demo logic, or use processed
        
    def train(self, df):
        """Trains the Isolation Forest model."""
        # We'll use just the raw features for simplicity in this demo, 
        # but in prod we'd use the processed ones from DataProcessor
        X = df[self.features]
        self.model.fit(X)
        print("Model trained.")
        
    def predict(self, df):
        """Returns the dataframe with an 'anomaly_score' and 'is_anomaly' column."""
        X = df[self.features]
        df = df.copy()
        
        # -1 for outliers, 1 for inliers
        df['anomaly_label'] = self.model.predict(X) 
        df['is_anomaly'] = df['anomaly_label'].apply(lambda x: True if x == -1 else False)
        df['anomaly_score'] = self.model.decision_function(X) # lower is more anomalous
        
        return df
    
    def save(self, path="models/isolation_forest.pkl"):
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {path}")
        
    def load(self, path="models/isolation_forest.pkl"):
        if os.path.exists(path):
            with open(path, 'rb') as f:
                self.model = pickle.load(f)
            print(f"Model loaded from {path}")
        else:
            print("Model file not found.")

if __name__ == "__main__":
    # Test/Train script
    try:
        df = pd.read_csv("data/synthetic_metrics.csv")
        detector = AnomalyDetector(contamination=0.05)
        detector.train(df)
        
        results = detector.predict(df)
        n_anomalies = results[results['is_anomaly'] == True].shape[0]
        print(f"Detected {n_anomalies} anomalies in training set.")
        
        detector.save()
        
    except FileNotFoundError:
        print("Metrics file not found. Run data/generator.py first.")
