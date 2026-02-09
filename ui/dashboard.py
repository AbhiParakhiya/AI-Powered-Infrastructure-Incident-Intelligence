import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import json
import os
import sys

# --- Path Setup for Direct Import ---
# Add parent directory to path so we can import 'models'
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from models.anomaly_detector import AnomalyDetector
from models.llm_engine import LLMEngine

st.set_page_config(page_title="AI Infrastructure Intelligence", layout="wide")

st.title("🤖 AI-Powered Infrastructure Incident Intelligence")

# --- Model Loading with Caching ---
@st.cache_resource
def load_models():
    """
    Load models once and cache them.
    Returns a tuple of (detector, llm_engine).
    """
    # 1. Anomaly Detector
    detector = AnomalyDetector()
    model_path = os.path.join(parent_dir, "models", "isolation_forest.pkl")
    if os.path.exists(model_path):
        detector.load(model_path)
    else:
        st.warning(f"⚠️ Pre-trained model not found at {model_path}. Anomaly detection will use an untrained model (metrics may be inaccurate).")
    
    # 2. LLM Engine
    # Initialize lazily or just here. Since it's cached, it's fine.
    try:
        llm_engine = LLMEngine()
    except Exception as e:
        st.error(f"Failed to load LLM Engine: {e}")
        llm_engine = None
        
    return detector, llm_engine

# Initialize models
detector, llm_engine = load_models()

# --- Sidebar ---
page = st.sidebar.selectbox("Navigate", ["Metrcis Dashboard (Anomaly Detection)", "Cognitive AI Assistant"])

# --- File Uploads ---
st.sidebar.markdown("---")
st.sidebar.subheader("Upload Data")
uploaded_metrics = st.sidebar.file_uploader("Upload Metrics (CSV)", type="csv")
uploaded_logs = st.sidebar.file_uploader("Upload Logs (JSON or CSV)", type=["json", "csv"])

def load_data():
    """Load data from uploads or local fallback."""
    df = None
    logs = None
    
    # metrics
    if uploaded_metrics:
        try:
            temp_df = pd.read_csv(uploaded_metrics)
            uploaded_metrics.seek(0) # Reset specific file pointer
            
            # Auto-detect if it's a log file
            if temp_df is not None:
                if 'cpu_usage' in temp_df.columns:
                    df = temp_df
                elif 'message' in temp_df.columns:
                     st.sidebar.info("💡 Auto-detected Log file in 'Metrics'. Using it for Logs.")
                     logs = temp_df.to_dict(orient='records')
                     df = None
                else:
                    df = temp_df # Let validation handle it later
        except Exception as e:
            st.error(f"Error reading uploaded metrics: {e}")
    else:
        # Fallback to local
        try:
            metrics_path = os.path.join(parent_dir, "data", "synthetic_metrics.csv")
            if os.path.exists(metrics_path):
                df = pd.read_csv(metrics_path)
            else:
                 st.warning("No metrics data found (Upload or Generate Data)")
        except Exception as e:
            st.error(f"Error loading local metrics: {e}")

    # logs
    if uploaded_logs:
         try:
             if uploaded_logs.name.endswith('.csv'):
                 df_logs = pd.read_csv(uploaded_logs)
                 uploaded_logs.seek(0) # Reset specific file pointer
                 logs = df_logs.to_dict(orient='records')
             else:
                 logs = json.load(uploaded_logs)
                 uploaded_logs.seek(0) # Reset specific file pointer
         except Exception as e:
             st.error(f"Error reading uploaded logs: {e}")
    
    # Fallback to local if no logs loaded yet
    if logs is None:
        try:
            logs_path = os.path.join(parent_dir, "data", "synthetic_logs.json")
            if os.path.exists(logs_path):
                with open(logs_path, "r") as f:
                    logs = json.load(f)
            else:
                st.warning("No logs data found (Upload or Generate Data)")
        except Exception as e:
            st.error(f"Error loading local logs: {e}")
            
    return df, logs

df, logs = load_data()

if page == "Metrcis Dashboard (Anomaly Detection)":
    st.header("INFRASTRUCTURE METRICS & ANOMALIES")
    
    if df is not None:
        # Check for standard columns
        standard_columns = ['cpu_usage', 'memory_usage']
        is_standard_format = all(col in df.columns for col in standard_columns)
        
        if is_standard_format:
            # --- Standard Mode (CPU/Memory) ---
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("CPU Utilization")
                st.line_chart(df['cpu_usage'])
            with col2:
                st.subheader("Memory Usage")
                st.line_chart(df['memory_usage'])
                
            # Detect Anomalies
            st.subheader("Anomaly Analysis")
            if st.button("Run Anomaly Detection"):
                try:
                    # DIRECT CALL to detector
                    results = detector.predict(df)
                    
                    # Filter anomalies
                    anomalies = results[results['is_anomaly'] == True]
                    anomalies_found = len(anomalies)
                    anomaly_indices = anomalies.index.tolist()
                    
                    st.success(f"Analysis Complete. Found {anomalies_found} anomalies.")
                    if anomalies_found > 0:
                        st.warning("Anomaly Indices detected: " + str(anomaly_indices))
                        
                        # Highlight on chart
                        # Plot only first 100 points for clarity if dataset is large, or all if small
                        limit = 100 if len(df) > 100 else len(df)
                        
                        fig, ax = plt.subplots(figsize=(10, 4))
                        ax.plot(df.index[:limit], df['cpu_usage'][:limit], label='CPU')
                        
                        # Filter anomalies that are within the view limit
                        visible_anomalies = anomalies[anomalies.index < limit]
                        ax.scatter(visible_anomalies.index, visible_anomalies['cpu_usage'], color='red', label='Anomaly', zorder=5)
                        
                        ax.legend()
                        st.pyplot(fig)
                except Exception as e:
                    st.error(f"Error during anomaly detection: {e}")
        
        else:
            # --- Dynamic Mode ---
            st.info("📊 **Dynamic Visualization Mode**")
            st.markdown("Displaying charts for all numeric columns found in the uploaded file.")
            
            numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
            
            if not numeric_cols:
                st.warning("No numeric columns found to visualize.")
            else:
                cols = st.columns(2)
                for i, col_name in enumerate(numeric_cols):
                    with cols[i % 2]:
                        st.subheader(f"{col_name}")
                        st.line_chart(df[col_name])
            
            st.warning("⚠️ Anomaly Detection is disabled because the file does not match the standard schema (cpu_usage, memory_usage).")

    elif logs is not None and uploaded_metrics is not None:
        st.info("📋 **Log File Detected**")
        st.markdown("It seems you uploaded specific logs to the Metrics dashboard.")
        st.warning("👉 **Please navigate to 'Cognitive AI Assistant' in the sidebar to analyze them.**")

elif page == "Cognitive AI Assistant":
    st.header("COGNITIVE AI ASSISTANT")
    
    if llm_engine is None:
        st.error("LLM Engine is not initialized. Please check logs.")
    
    tab1, tab2 = st.tabs(["Incident Summarization", "Q&A Chat"])
    
    with tab1:
        st.subheader("Log Summarization")
        if logs:
            # --- Visualizations ---
            st.subheader("Log Analytics")
            df_analytics = pd.DataFrame(logs)
            
            # Layout: Pie Chart (Severity) and Bar Chart (Components)
            col1, col2 = st.columns(2)
            
            with col1:
                if 'level' in df_analytics.columns:
                    st.caption("Severity Distribution")
                    level_counts = df_analytics['level'].value_counts()
                    fig, ax = plt.subplots(figsize=(4, 4))
                    ax.pie(level_counts, labels=level_counts.index, autopct='%1.1f%%', startangle=140, colors=['#ff9999','#66b3ff','#99ff99','#ffcc99'])
                    ax.axis('equal') 
                    st.pyplot(fig)
            
            with col2:
                if 'component' in df_analytics.columns:
                    st.caption("Logs by Component")
                    component_counts = df_analytics['component'].value_counts()
                    st.bar_chart(component_counts)

            # Timeline Analysis
            if 'timestamp' in df_analytics.columns:
                try:
                    df_analytics['dt'] = pd.to_datetime(df_analytics['timestamp'])
                    timeline = df_analytics.set_index('dt').resample('H').size()
                    st.caption("Log Volume Trend (Hourly)")
                    st.line_chart(timeline)
                except Exception as e:
                    # Fallback if timestamp parsing fails
                    # st.warning(f"Could not generate timeline: {e}")
                    pass

            st.divider()
            # --- End Visualizations ---

            st.write("Recent System Logs (Raw):")
            st.dataframe(pd.DataFrame(logs).head(5))
            
            if st.button("Summarize Incident with AI"):
                if llm_engine:
                    with st.spinner("Generating summary..."):
                        try:
                            # DIRECT CALL to llm_engine
                            summary = llm_engine.summarize_incident(logs)
                            st.info("📝 **AI Summary:**")
                            st.write(summary)
                        except Exception as e:
                            st.error(f"Error generating summary: {e}")
                else:
                    st.error("AI Engine not available.")
        
    with tab2:
        st.subheader("Ask the Assistant")
        
        # Suggested Prompts
        st.markdown("##### 💡 Suggested Questions")
        prompts = [
            "Summarize the critical errors from the last 24 hours.",
            "What is the root cause of the latest anomaly?",
            "Explain the sudden spike in CPU usage.",
            "Which component has the most error logs?",
            "Are there any recurring patterns in the failure logs?",
            "How does the memory usage correlate with error frequency?",
            "Identify any security-related events in the logs.",
            "What steps should I take to resolve the database connection timeout?",
            "Compare the error rate between Auth and Database.",
            "Generate a post-mortem report for the recent outage."
        ]
        
        cols = st.columns(2)
        selected_prompt = None
        for i, prompt in enumerate(prompts):
            if cols[i % 2].button(prompt, key=f"prompt_{i}"):
                selected_prompt = prompt
        
        user_input = st.text_input("Ask a question about infrastructure (e.g., 'Why did latency spike?')")
        
        # Determine effective query
        query_to_run = selected_prompt if selected_prompt else user_input
        
        if query_to_run:
            if selected_prompt:
                 st.info(f"🚀 Running suggested query: **{query_to_run}**")
            
            if llm_engine:
                with st.spinner("Thinking..."):
                    try:
                        # DIRECT CALL to llm_engine
                        # 1. Chat Response
                        response = llm_engine.chat_response(query_to_run, current_context=logs if logs else [])
                        st.chat_message("assistant").write(response)
                        
                        # 2. Root Cause (always run for extra insight context)
                        root_cause = llm_engine.analyze_root_cause(query_to_run, logs=logs if logs else [])
                        with st.expander("Root Cause Analysis"):
                            st.write(root_cause)
                            
                    except Exception as e:
                        st.error(f"Error processing query: {e}")
            else:
                 st.error("AI Example not available.")
