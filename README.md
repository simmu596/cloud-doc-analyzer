# ☁️ CloudDocAnalyzer AI

**Cloud-Native Intelligent Document Analysis System** powered by Streamlit, Python NLP, and Machine Learning.

## 🚀 Features

- **Multi-Format Support**: TXT, PDF, DOCX, PNG, JPG
- **Intelligent OCR**: Extract text from images
- **AI-Powered Analysis**:
  - Document Summarization (Extractive & Abstractive)
  - Sentiment Analysis
  - Named Entity Recognition (NER)
  - Keyword Extraction
  - Readability Metrics
  - Topic Detection
- **Cloud Storage Ready**: AWS S3, Azure Blob, Google Cloud Storage
- **Interactive Visualizations**: Plotly charts and Streamlit widgets
- **Cloud-Native Architecture**: Containerized with Docker

## 📁 Project Structure

```
cloud_doc_analyzer_streamlit/
├── app.py                     # Main Streamlit application
├── config.py                  # Configuration management
├── requirements.txt           # Python dependencies
├── Dockerfile                 # Container configuration
├── docker-compose.yml         # Docker compose (optional)
├── .env.example               # Environment variables template
├── .gitignore                 # Git ignore rules
├── README.md                  # This file
├── src/
│   ├── __init__.py
│   ├── document_processor.py  # File extraction engine
│   ├── ai_engine.py           # NLP/ML analysis engine
│   ├── cloud_storage.py       # Cloud storage abstraction
│   ├── visualization.py       # Result visualizations
│   └── utils.py               # Utility functions
└── temp_uploads/              # Local storage directory
```

## 🛠️ Installation

### Local Development

```bash
# Clone repository
git clone <repo-url>
cd cloud_doc_analyzer_streamlit

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download spaCy model (optional, for NER)
python -m spacy download en_core_web_sm

# Install Tesseract OCR (optional, for image text extraction)
# Windows: https://github.com/UB-Mannheim/tesseract/wiki
# Linux: sudo apt-get install tesseract-ocr
# Mac: brew install tesseract

# Run application
streamlit run app.py
```

### Docker Deployment

```bash
# Build Docker image
docker build -t cloud-doc-analyzer .

# Run container
docker run -p 8501:8501 cloud-doc-analyzer
```

### Docker Compose

```bash
docker-compose up --build
```

## ⚙️ Configuration

Copy `.env.example` to `.env` and configure:

```env
# Cloud Storage (Optional)
AWS_ACCESS_KEY_ID=your_key
AWS_SECRET_ACCESS_KEY=your_secret
S3_BUCKET_NAME=your_bucket

# Azure
AZURE_STORAGE_CONNECTION_STRING=your_connection_string
AZURE_CONTAINER_NAME=your_container

# Google Cloud
GOOGLE_APPLICATION_CREDENTIALS=path/to/credentials.json
GCS_BUCKET_NAME=your_bucket
```

## 🌐 Deployment

### Streamlit Cloud

1. Push to GitHub
2. Connect repository to [Streamlit Cloud](https://streamlit.io/cloud)
3. Deploy with one click

### AWS ECS/Fargate

```bash
# Push to ECR
aws ecr get-login-password | docker login --username AWS --password-stdin <account>.dkr.ecr.<region>.amazonaws.com
docker tag cloud-doc-analyzer:latest <account>.dkr.ecr.<region>.amazonaws.com/cloud-doc-analyzer:latest
docker push <account>.dkr.ecr.<region>.amazonaws.com/cloud-doc-analyzer:latest
```

### Azure Container Instances

```bash
az container create \
  --resource-group myResourceGroup \
  --name cloud-doc-analyzer \
  --image cloud-doc-analyzer:latest \
  --dns-name-label cloud-doc-analyzer \
  --ports 8501
```

## 📊 Analysis Capabilities

| Feature | Technology |
|---------|-----------|
| Text Extraction | PyPDF2, python-docx, PIL |
| OCR | pytesseract |
| Summarization | NLTK + Transformers (BART) |
| Sentiment | TextBlob |
| NER | spaCy |
| Keywords | scikit-learn TF-IDF |
| Visualizations | Plotly + Streamlit |

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## 📄 License

MIT License - see LICENSE file for details.

---
Built with ❤️ using Streamlit | Cloud Native Ready | AI-Powered
