import pandas as pd
from sklearn.preprocessing import StandardScaler
import json

class DataProcessor:
    def __init__(self):
        self.scaler = StandardScaler()
        
    def process_metrics(self, df):
        """Processes metrics: handling missing values, scaling, and rolling averages."""
        df = df.copy()
        
        # Fill missing values (if any)
        df.fillna(method='ffill', inplace=True)
        
        # Feature Engineering: Rolling stats
        df['cpu_rolling_mean'] = df['cpu_usage'].rolling(window=5, min_periods=1).mean()
        df['memory_rolling_mean'] = df['memory_usage'].rolling(window=5, min_periods=1).mean()
        
        # Scaling numerical features for ML
        features = ['cpu_usage', 'memory_usage', 'cpu_rolling_mean', 'memory_rolling_mean']
        df[features] = self.scaler.fit_transform(df[features])
        
        return df

    def process_logs(self, logs_path):
        """Simple log loading and string formatting."""
        with open(logs_path, 'r') as f:
            logs = json.load(f)
        
        # Create a text representation for LLM ingestion
        processed_logs = []
        for log in logs:
            text = f"{log['timestamp']} | {log['level']} | {log['component']} : {log['message']}"
            processed_logs.append(text)
            
        return processed_logs

if __name__ == "__main__":
    # Test pipeline
    processor = DataProcessor()
    
    # Load and process metrics
    try:
        raw_df = pd.read_csv("data/synthetic_metrics.csv")
        processed_df = processor.process_metrics(raw_df)
        print("Metrics processing successful (head):")
        print(processed_df.head())
    except FileNotFoundError:
        print("Run generator.py first!")
