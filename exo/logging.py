import logging
import json
import os
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from smolagents.monitoring import LogLevel

def get_log_level(log_level: str) -> LogLevel:
    if log_level.upper() == "OFF":
        return LogLevel.OFF
    elif log_level.upper() == "ERROR":
        return LogLevel.ERROR
    elif log_level.upper() == "INFO":
        return LogLevel.INFO
    elif log_level.upper() == "DEBUG":
        return LogLevel.DEBUG
    else:
        return LogLevel.INFO  # Default to INFO level
        
# Create logs directory
logs_dir = "data/logs"
os.makedirs(logs_dir, exist_ok=True)


def get_console_file(run_name, task_id):
    """
    Returns a file object for rich console that writes to data/logs/{run_name}/{task_id}.log
    """
    run_dir = os.path.join(logs_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, f"{task_id}.log")
    return open(log_file, "w")
