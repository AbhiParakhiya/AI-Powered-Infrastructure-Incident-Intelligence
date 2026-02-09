from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import uvicorn
import os
import sys
import io
import json
from contextlib import asynccontextmanager

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import our modules
from models.anomaly_detector import AnomalyDetector
from models.llm_engine import LLMEngine

class MetricPoint(BaseModel):
    timestamp: str
    cpu_usage: float
    memory_usage: float

class LogEntry(BaseModel):
    timestamp: str
    level: str
    component: str
    message: str

class IncidentQuery(BaseModel):
    query: str
    logs: Optional[List[dict]] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML models on startup."""
    try:
        # Resolve absolute path to model
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_dir, "models", "isolation_forest.pkl")
        detector.load(model_path)
        print(f"Model loaded from {model_path}")
    except Exception as e:
        print(f"Warning: ML model not found or failed to load: {e}. API will use untrained model.")
    yield
    # Clean up resources if needed (shutdown)

app = FastAPI(title="AI Incident Intelligence API", version="1.0", lifespan=lifespan)

# Global instances
detector = AnomalyDetector()
llm_engine = None # Lazy load to prevent startup timeout

def get_llm():
    global llm_engine
    if llm_engine is None:
        llm_engine = LLMEngine()
    return llm_engine

@app.get("/")
def health_check():
    return {"status": "ok", "service": "Incident Intelligence AI"}

@app.post("/upload/metrics")
async def upload_metrics(file: UploadFile = File(...)):
    """Analyze metrics from an uploaded CSV file."""
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="File must be a CSV.")
    
    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
        
        required_columns = ['cpu_usage', 'memory_usage']
        if not all(col in df.columns for col in required_columns):
             raise HTTPException(status_code=400, detail=f"Missing required columns: {required_columns}. Found: {list(df.columns)}")
        
        # Run prediction
        results = detector.predict(df)
        
        # Filter only anomalies to return
        anomalies = results[results['is_anomaly'] == True]
        
        return {
            "total_processed": len(results),
            "anomalies_found": len(anomalies),
            "anomaly_indices": anomalies.index.tolist()
        }
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze/logs/upload")
async def analyze_logs_upload(file: UploadFile = File(...)):
    """Analyze logs from an uploaded file (JSON or CSV)."""
    try:
        content = await file.read()
        logs = []
        
        if file.filename.endswith('.csv'):
            df = pd.read_csv(io.BytesIO(content))
            logs = df.to_dict(orient='records')
        elif file.filename.endswith('.json'):
            logs = json.loads(content)
        else:
            raise HTTPException(status_code=400, detail="File must be JSON or CSV.")
            
        engine = get_llm()
        summary = engine.summarize_incident(logs)
        return {"summary": summary}
        
    except HTTPException as he:
        raise he
    except Exception as e:
         raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze/metrics")
def analyze_metrics(metrics: List[MetricPoint]):
    """Detect anomalies in a batch of metrics."""
    if not metrics:
        return {"anomalies": []}
    
    data = pd.DataFrame([m.dict() for m in metrics])
    
    # Run prediction
    results = detector.predict(data)
    
    # Filter only anomalies to return
    anomalies = results[results['is_anomaly'] == True]
    
    return {
        "total_processed": len(results),
        "anomalies_found": len(anomalies),
        "anomaly_indices": anomalies.index.tolist()
    }

@app.post("/analyze/incident/summarize")
def summarize_incident(logs: List[LogEntry]):
    """Summarize a list of logs."""
    engine = get_llm()
    log_dicts = [l.dict() for l in logs]
    summary = engine.summarize_incident(log_dicts)
    return {"summary": summary}

@app.post("/assistant/chat")
def chat_with_assistant(query: IncidentQuery):
    """Chat endpoint for the AI assistant."""
    engine = get_llm()
    # Pass the logs context to the engine
    response = engine.chat_response(query.query, current_context=query.logs)
    root_cause = engine.analyze_root_cause(query.query, logs=query.logs)
    
    return {
        "response": response,
        "root_cause_analysis": root_cause
    }

if __name__ == "__main__":
    # reload=True can cause 'ValueError: signal only works in main thread' on Windows 
    # when run programmatically. We disable it here.
    # To use reload, please use the CLI command: uvicorn api.app:app --reload
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=False)
