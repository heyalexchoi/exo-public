# Use an official Python runtime as a parent image. lock to debian 12.
FROM python:3.11-slim-bookworm

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive

# Set working directory
WORKDIR /app
RUN mkdir -p /app/data

# create empty pywikibot config so that it will read the PYWIKIBOT_DIR env var
RUN echo "# pywikibot config" > /app/data/user-config.py

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    graphviz \
    graphviz-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# CLAUDE CODE
# Install Node.js - minimal approach
RUN apt-get update && apt-get install -y \
    nodejs npm \
    --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

RUN npm install -g @anthropic-ai/claude-code

# general dependencies
# Copy requirements first to leverage Docker cache
COPY requirements.txt requirements-test.txt requirements.lock overrides.txt ./

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
ENV UV_SYSTEM_PYTHON=1
# Install Python dependencies
RUN uv pip install -r requirements.lock --override overrides.txt \
    && uv pip install -r requirements-test.txt


# Create a non-root user with proper home directory permissions
# /usr/local/ is very convenient for being able to install python packages, etc, but possibly not appropriate for production
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app /home/appuser


# put playwright browsers in appuser home dir
ENV PLAYWRIGHT_BROWSERS_PATH=/home/appuser/browsers
RUN python -m playwright install --with-deps chromium \
    && chown -R appuser:appuser $PLAYWRIGHT_BROWSERS_PATH

# catchsegv
RUN apt-get update && apt-get install -y \
    libc6-dbg  libc-bin \
    --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

# Copy the rest of the application
COPY --chown=appuser:appuser . .

# switch to non-root user
USER appuser

# Command to run the application
CMD ["/bin/bash"] 