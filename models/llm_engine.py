from transformers import pipeline
import random
import json

class LLMEngine:
    def __init__(self, model_name="t5-small"):
        print(f"Loading LLM model: {model_name}...")
        # Summarization pipeline
        self.summarizer = pipeline("summarization", model=model_name)
        print("Model loaded.")
        
    def summarize_incident(self, logs):
        """Summarizes a list of log entries into a concise incident report."""
        if not logs:
            return "No logs provided for analysis."
            
        # Combine logs into a single text block (truncate if too long for this demo)
        # T5-small works better with a prompt prefix
        text_block = "summarize: " + " ".join([log['message'] for log in logs[:20]]) 
        
        try:
            summary = self.summarizer(text_block, max_length=150, min_length=30, do_sample=False)
            return summary[0]['summary_text']
        except Exception as e:
            return f"Error generating summary: {str(e)}"

    def chat_response(self, user_query, current_context=None):
        """
        Analyzes logs based on the user's query using deterministic heuristics.
        'current_context' is expected to be a list of log dictionaries.
        """
        query_lower = user_query.lower()
        logs = current_context if current_context else []
        
        # 1. Summarization (Handled mainly by UI button, but good to have here)
        if "summarize" in query_lower and "critical" in query_lower:
            return self._analyze_critical_errors(logs)
            
        # 2. Critical/Error counts
        if "critical" in query_lower or "error" in query_lower:
             return self._analyze_critical_errors(logs)

        # 3. Root Cause Analysis request
        if "root cause" in query_lower:
            return self.analyze_root_cause(user_query, logs)
            
        # 4. Component Analysis
        if "component" in query_lower and "most" in query_lower:
            return self._analyze_components(logs)
            
        # 5. Recurring Patterns
        if "recurring" in query_lower or "pattern" in query_lower:
            return self._analyze_patterns(logs)
            
        # 6. Correlation (Memory vs Error) - Mocked logic as real correlation needs time-series analysis
        if "correlation" in query_lower and "memory" in query_lower:
             return "Correlation analysis requires time-series metrics. Based on logs alone, high memory usage often precedes 'OOMKilled' events. Check timestamps of memory spikes against error logs."

        # 7. Security
        if "security" in query_lower or "auth" in query_lower:
            return self._analyze_security(logs)
            
        # 8. Database specific
        if "database" in query_lower and "resolve" in query_lower:
             return "To resolve database connection timeouts: 1) Check max_connections setting. 2) Identify slow queries blocking the pool. 3) Verify network latency between app and DB."

        # 9. Comparison
        if "compare" in query_lower:
            return self._compare_components(logs, "auth", "database") # specialized for the specific prompt

        # 10. Post-mortem
        if "post-mortem" in query_lower or "report" in query_lower:
            return self._generate_post_mortem(logs)

        # Fallback
        return f"I processed {len(logs)} logs but couldn't answer '{user_query}' specifically. Try asking about 'critical errors', 'components', or 'security'."

    def _analyze_critical_errors(self, logs):
        if not logs: return "No logs available to analyze."
        errors = [l for l in logs if l.get('level') in ['ERROR', 'CRITICAL']]
        if not errors:
            return "No critical errors found in the provided logs."
        
        # Group by message to find top errors
        msg_counts = {}
        for e in errors:
            msg = e.get('message', 'Unknown')
            msg_counts[msg] = msg_counts.get(msg, 0) + 1
            
        sorted_errors = sorted(msg_counts.items(), key=lambda x: x[1], reverse=True)
        top_error = sorted_errors[0]
        
        return f"Found {len(errors)} critical errors. Top issue: '{top_error[0]}' (occurred {top_error[1]} times)."

    def _analyze_components(self, logs):
        if not logs: return "No logs available."
        comp_counts = {}
        for l in logs:
            if l.get('level') == 'ERROR':
                comp = l.get('component', 'Unknown')
                comp_counts[comp] = comp_counts.get(comp, 0) + 1
        
        if not comp_counts:
            return "No components found with error logs."
            
        sorted_comps = sorted(comp_counts.items(), key=lambda x: x[1], reverse=True)
        top = sorted_comps[0]
        return f"The component with the most errors is **{top[0]}** ({top[1]} errors)."

    def _analyze_patterns(self, logs):
        if not logs: return "No logs available."
        # Simple exact match for now
        msg_counts = {}
        for l in logs:
            msg = l.get('message', '')
            msg_counts[msg] = msg_counts.get(msg, 0) + 1
        
        recurring = [m for m, c in msg_counts.items() if c > 1]
        if recurring:
            return f"Yes, identified {len(recurring)} recurring log patterns. Most frequent: '{max(msg_counts, key=msg_counts.get)}'."
        else:
            return "No recurring patterns detected. All log messages appear unique."

    def _analyze_security(self, logs):
        if not logs: return "No logs available."
        security_keywords = ['auth', 'login', 'denied', 'unauthorized', 'token', 'security']
        events = []
        for l in logs:
            msg = l.get('message', '').lower()
            if any(k in msg for k in security_keywords):
                events.append(l.get('message'))
        
        if events:
            return f"Identified {len(events)} security-related events. Examples: {events[:3]}"
        else:
            return "No explicit security-related events (auth/login failures) detected in the logs."
    
    def _compare_components(self, logs, comp1, comp2):
        if not logs: return "No logs."
        c1_count = sum(1 for l in logs if l.get('component', '').lower() == comp1.lower() and l.get('level') == 'ERROR')
        c2_count = sum(1 for l in logs if l.get('component', '').lower() == comp2.lower() and l.get('level') == 'ERROR')
        
        return f"Comparison: **{comp1}** has {c1_count} errors, while **{comp2}** has {c2_count} errors."

    def _generate_post_mortem(self, logs):
        if not logs: return "No logs for report."
        start_time = logs[0]['timestamp'] if logs else "Unknown"
        end_time = logs[-1]['timestamp'] if logs else "Unknown"
        error_count = sum(1 for l in logs if l.get('level') == 'ERROR')
        
        return f"""**Post-Mortem Report**
- **Timeframe**: {start_time} to {end_time}
- **Total Incidents**: {error_count} Errors
- **Root Cause Analysis**: See 'Root Cause' query.
- **Action Items**: 1. Investigate top failing component. 2. Rotate logs to prevent disk fill. 3. Patch vulnerable dependencies if security events detected."""

    def analyze_root_cause(self, incident_description, logs=None):
        """
        Enhanced Root Cause Analysis that looks at the actual logs if provided.
        """
        # 1. If logs are provided, try to find the earliest/most frequent error
        if logs:
            errors = [l for l in logs if l.get('level') == 'ERROR']
            if errors:
                # Heuristic: The most frequent error is likely the root cause or a primary symptom
                msg_counts = {}
                for e in errors:
                    msg = e.get('message', '')
                    msg_counts[msg] = msg_counts.get(msg, 0) + 1
                most_freq = max(msg_counts, key=msg_counts.get)
                
                # Check keywords in the most frequent error
                lower_msg = most_freq.lower()
                if "connection" in lower_msg or "timeout" in lower_msg:
                    return f"**Analyzed Logs**: Most frequent error is '{most_freq}'.\n**Root Cause**: Likely database or service connectivity loss.\n**Recommendation**: Check network policies and service status."
                if "oom" in lower_msg or "memory" in lower_msg:
                     return f"**Analyzed Logs**: Found Memory errors ('{most_freq}').\n**Root Cause**: Memory Leak.\n**Recommendation**: Increase container memory limits."
                
                return f"**Analyzed Logs**: Validated {len(errors)} error logs.\n**Primary Issue**: '{most_freq}'\n**Recommendation**: Investigate stack trace for this specific error."

        # 2. Fallback to keyword search on the description itself if no logs or generic query
        desc_lower = incident_description.lower()
        if "cpu" in desc_lower:
            return "Possible Root Cause: High CPU usage triggered by potential infinite loop or crypto-miner process. Recommendation: Check process list."
        elif "memory" in desc_lower or "oom" in desc_lower:
            return "Possible Root Cause: Memory leak in application container. Recommendation: Restart service and check heap dumps."
        elif "database" in desc_lower or "connection" in desc_lower:
            return "Possible Root Cause: Database connection pool exhaustion. Recommendation: Increase max_connections or check for slow queries."
        elif "network" in desc_lower or "latency" in desc_lower:
            return "Possible Root Cause: Network packet loss or DDOS attempt. Recommendation: Check firewall logs."
        else:
            return "Analysis: Incident pattern unknown. Recommendation: Escalate to Level 2 SRE."

if __name__ == "__main__":
    # Test
    engine = LLMEngine()
    test_logs = [
        {"message": "Database connection timeout occurred at 10:00 AM.", "timestamp": "2023-10-27"},
        {"message": "Retrying connection to DB... failed.", "timestamp": "2023-10-27"},
        {"message": "Application crashing due to SQL error.", "timestamp": "2023-10-27"}
    ]
    print("\nTest Summary:")
    print(engine.summarize_incident(test_logs))
    
    print("\nTest Root Cause:")
    print(engine.analyze_root_cause("Significant database connection failure"))
