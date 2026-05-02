# CloudDocAnalyzer AI - Docker Image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    libtesseract-dev \
    poppler-utils \
    curl \
    gcc \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download spaCy model
RUN python -m spacy download en_core_web_sm || true

# Pre-download NLTK data and TextBlob corpora for faster startup
# Note: punkt_tab is NOT needed - we use built-in tokenizers
ENV NLTK_DATA=/root/nltk_data
RUN python -c "import nltk; \
    import os; \
    os.makedirs('/root/nltk_data', exist_ok=True); \
    nltk.download('punkt', quiet=True, download_dir='/root/nltk_data'); \
    nltk.download('stopwords', quiet=True, download_dir='/root/nltk_data'); \
    nltk.download('averaged_perceptron_tagger', quiet=True, download_dir='/root/nltk_data')" || \
    echo "Warning: NLTK download failed, will retry at runtime"
RUN python -c "from textblob import download_corpora; download_corpora.download_all()" || true

# Copy application code
COPY . .

# Create temp uploads directory
RUN mkdir -p temp_uploads

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Run Streamlit
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]

