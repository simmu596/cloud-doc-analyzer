"""Cloud-native configuration management."""
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    """Application configuration with environment variable support."""
    APP_NAME = os.getenv("APP_NAME", "CloudDocAnalyzer")
    APP_VERSION = os.getenv("APP_VERSION", "1.0.0")
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"
    
    # Streamlit
    STREAMLIT_PORT = int(os.getenv("STREAMLIT_SERVER_PORT", "8501"))
    STREAMLIT_HEADLESS = os.getenv("STREAMLIT_SERVER_HEADLESS", "true").lower() == "true"
    
    # Cloud Storage
    AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID", "")
    AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "")
    AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
    S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "")
    
    AZURE_STORAGE_CONNECTION_STRING = os.getenv("AZURE_STORAGE_CONNECTION_STRING", "")
    AZURE_CONTAINER_NAME = os.getenv("AZURE_CONTAINER_NAME", "")
    
    GOOGLE_APPLICATION_CREDENTIALS = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
    GCS_BUCKET_NAME = os.getenv("GCS_BUCKET_NAME", "")
    
    # AI Models
    SPACY_MODEL = os.getenv("SPACY_MODEL", "en_core_web_sm")
    TRANSFORMER_MODEL = os.getenv("TRANSFORMER_MODEL", "facebook/bart-large-cnn")
    
    # Processing
    MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))
    ENABLE_OCR = os.getenv("ENABLE_OCR", "true").lower() == "true"
    OCR_LANGUAGE = os.getenv("OCR_LANGUAGE", "eng")
    
    @classmethod
    def is_cloud_storage_configured(cls) -> bool:
        """Check if any cloud storage provider is configured."""
        return any([
            cls.S3_BUCKET_NAME,
            cls.AZURE_CONTAINER_NAME,
            cls.GCS_BUCKET_NAME
        ])
    
    @classmethod
    def get_storage_mode(cls) -> str:
        """Return active storage mode."""
        if cls.S3_BUCKET_NAME:
            return "s3"
        elif cls.AZURE_CONTAINER_NAME:
            return "azure"
        elif cls.GCS_BUCKET_NAME:
            return "gcs"
        return "local"

