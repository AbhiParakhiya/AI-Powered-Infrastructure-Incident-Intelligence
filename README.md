# AI-Powered Infrastructure Incident Intelligence Platform

A cognitive system that uses Machine Learning (Isolation Forest) and Foundation Models (LLMs) to analyze infrastructure metrics and incident logs.

## Features
- **Metric Anomaly Detection**: Identifies spikes in CPU/Memory usage.
- **Incident Summarization**: Uses NLP to summarize complex log data.
- **AI Assistant**: Q&A interface for SRE teams.

## Structure
- `data/`: Synthetic data generation and processing.
- `models/`: ML and LLM model definitions.
- `api/`: FastAPI backend.
- `ui/`: Streamlit dashboard.

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Run data generator: `python data/generator.py`
3. Start API: `uvicorn api.app:app --reload`
4. Start Dashboard: `streamlit run ui/dashboard.py`
