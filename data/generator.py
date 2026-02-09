import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import json

def generate_metrics(n_samples=1000, anomaly_rate=0.05):
    """Generates synthetic CPU and Memory metrics with anomalies."""
    base_time = datetime.now() - timedelta(minutes=n_samples)
    timestamps = [base_time + timedelta(minutes=i) for i in range(n_samples)]
    
    # Base patterns
    cpu = np.random.normal(loc=30, scale=5, size=n_samples) # Normal usage around 30%
    memory = np.random.normal(loc=40, scale=3, size=n_samples) # Normal usage around 40%
    
    # Inject anomalies
    n_anomalies = int(n_samples * anomaly_rate)
    anomaly_indices = np.random.choice(n_samples, n_anomalies, replace=False)
    
    for idx in anomaly_indices:
        cpu[idx] = np.random.uniform(85, 100) # CPU Spike
        memory[idx] = np.random.uniform(80, 95) # Memory Spike
        
    df = pd.DataFrame({
        'timestamp': timestamps,
        'cpu_usage': cpu,
        'memory_usage': memory,
        'is_anomaly': [1 if i in anomaly_indices else 0 for i in range(n_samples)]
    })
    
    return df

def generate_logs(n_samples=100):
    """Generates synthetic system logs and incident tickets."""
    log_levels = ['INFO', 'WARNING', 'ERROR']
    components = ['Database', 'Webserver', 'AuthService', 'PaymentGateway']
    messages = {
        'INFO': ['Health check passed', 'User logged in', 'Transaction completed'],
        'WARNING': ['High latency detected', 'Memory usage nearing limit', 'Retrying connection'],
        'ERROR': ['Connection timeout', 'Database deadlock', 'Service unavailable', 'Out of memory']
    }
    
    logs = []
    base_time = datetime.now()
    
    for _ in range(n_samples):
        level = np.random.choice(log_levels, p=[0.7, 0.2, 0.1])
        component = np.random.choice(components)
        msg_template = np.random.choice(messages[level])
        timestamp = base_time - timedelta(minutes=np.random.randint(0, 1000))
        
        log_entry = {
            'timestamp': timestamp.isoformat(),
            'level': level,
            'component': component,
            'message': f"[{component}] {msg_template}. Details: {random.randint(100,999)}"
        }
        logs.append(log_entry)
        
    return logs

if __name__ == "__main__":
    print("Generating synthetic data...")
    metrics_df = generate_metrics(n_samples=500)
    metrics_df.to_csv("data/synthetic_metrics.csv", index=False)
    print(f"Metrics saved to data/synthetic_metrics.csv ({len(metrics_df)} rows)")
    
    logs = generate_logs(n_samples=50)
    with open("data/synthetic_logs.json", "w") as f:
        json.dump(logs, f, indent=2)
    print(f"Logs saved to data/synthetic_logs.json ({len(logs)} entries)")
