import os
import subprocess
import time

def setup_project():
    print("--- AI Incident Intelligence Platform Setup ---")
    
    # Check Data
    if not os.path.exists("data/synthetic_metrics.csv"):
        print("[1/3] Generating Synthetic Data...")
        subprocess.run(["python", "data/generator.py"])
    else:
        print("[1/3] Data already exists.")
        
    # Check Model
    if not os.path.exists("models/isolation_forest.pkl"):
        print("[2/3] Training Anomaly Detector...")
        subprocess.run(["python", "models/anomaly_detector.py"])
    else:
        print("[2/3] Model already trained.")
        
    print("[3/3] Setup Complete.")
    print("\nTo run the system, open two separate terminals:")
    print("\nTerminal 1 (Backend API):")
    print("uvicorn api.app:app --reload")
    print("\nTerminal 2 (Frontend Dashboard):")
    print("streamlit run ui/dashboard.py")

if __name__ == "__main__":
    setup_project()
