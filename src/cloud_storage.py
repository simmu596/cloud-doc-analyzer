"""Cloud storage abstraction layer (AWS S3, Azure Blob, GCS, Local)."""
import os
import shutil
from abc import ABC, abstractmethod
from datetime import datetime
from typing import BinaryIO, Dict, List, Optional

from config import Config
from .utils import generate_doc_id, logger


class StorageProvider(ABC):
    """Abstract base class for cloud storage providers."""
    
    @abstractmethod
    def upload(self, file_data: bytes, filename: str, doc_id: str) -> Dict:
        pass
    
    @abstractmethod
    def download(self, doc_id: str) -> Optional[bytes]:
        pass
    
    @abstractmethod
    def list_files(self) -> List[Dict]:
        pass
    
    @abstractmethod
    def delete(self, doc_id: str) -> bool:
        pass


class LocalStorage(StorageProvider):
    """Local filesystem storage provider."""
    
    def __init__(self, base_path: str = "./temp_uploads"):
        self.base_path = os.path.abspath(base_path)
        os.makedirs(self.base_path, exist_ok=True)
        logger.info(f"Initialized local storage at {self.base_path}")
    
    def upload(self, file_data: bytes, filename: str, doc_id: str) -> Dict:
        filepath = os.path.join(self.base_path, f"{doc_id}_{filename}")
        with open(filepath, "wb") as f:
            f.write(file_data)
        
        return {
            "provider": "local",
            "doc_id": doc_id,
            "path": filepath,
            "size": len(file_data),
            "timestamp": datetime.now().isoformat(),
        }
    
    def download(self, doc_id: str) -> Optional[bytes]:
        for fname in os.listdir(self.base_path):
            if fname.startswith(doc_id):
                with open(os.path.join(self.base_path, fname), "rb") as f:
                    return f.read()
        return None
    
    def list_files(self) -> List[Dict]:
        files = []
        for fname in os.listdir(self.base_path):
            fpath = os.path.join(self.base_path, fname)
            stat = os.stat(fpath)
            files.append({
                "name": fname,
                "size": stat.st_size,
                "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            })
        return files
    
    def delete(self, doc_id: str) -> bool:
        for fname in os.listdir(self.base_path):
            if fname.startswith(doc_id):
                os.remove(os.path.join(self.base_path, fname))
                return True
        return False


class S3Storage(StorageProvider):
    """AWS S3 storage provider."""
    
    def __init__(self):
        import boto3
        self.client = boto3.client(
            "s3",
            aws_access_key_id=Config.AWS_ACCESS_KEY_ID,
            aws_secret_access_key=Config.AWS_SECRET_ACCESS_KEY,
            region_name=Config.AWS_REGION,
        )
        self.bucket = Config.S3_BUCKET_NAME
        logger.info(f"Initialized S3 storage: {self.bucket}")
    
    def upload(self, file_data: bytes, filename: str, doc_id: str) -> Dict:
        key = f"documents/{doc_id}/{filename}"
        self.client.put_object(Bucket=self.bucket, Key=key, Body=file_data)
        return {
            "provider": "s3",
            "doc_id": doc_id,
            "bucket": self.bucket,
            "key": key,
            "size": len(file_data),
            "timestamp": datetime.now().isoformat(),
        }
    
    def download(self, doc_id: str) -> Optional[bytes]:
        # Implementation would require storing the exact key
        logger.warning("S3 download not fully implemented in demo")
        return None
    
    def list_files(self) -> List[Dict]:
        response = self.client.list_objects_v2(Bucket=self.bucket, Prefix="documents/")
        return [
            {"name": obj["Key"], "size": obj["Size"], "modified": obj["LastModified"].isoformat()}
            for obj in response.get("Contents", [])
        ]
    
    def delete(self, doc_id: str) -> bool:
        logger.warning("S3 delete not fully implemented in demo")
        return False


class AzureStorage(StorageProvider):
    """Azure Blob storage provider."""
    
    def __init__(self):
        from azure.storage.blob import BlobServiceClient
        self.client = BlobServiceClient.from_connection_string(Config.AZURE_STORAGE_CONNECTION_STRING)
        self.container = self.client.get_container_client(Config.AZURE_CONTAINER_NAME)
        logger.info(f"Initialized Azure storage: {Config.AZURE_CONTAINER_NAME}")
    
    def upload(self, file_data: bytes, filename: str, doc_id: str) -> Dict:
        blob_name = f"documents/{doc_id}/{filename}"
        self.container.upload_blob(name=blob_name, data=file_data, overwrite=True)
        return {
            "provider": "azure",
            "doc_id": doc_id,
            "container": Config.AZURE_CONTAINER_NAME,
            "blob": blob_name,
            "size": len(file_data),
            "timestamp": datetime.now().isoformat(),
        }
    
    def download(self, doc_id: str) -> Optional[bytes]:
        logger.warning("Azure download not fully implemented in demo")
        return None
    
    def list_files(self) -> List[Dict]:
        return [
            {"name": blob.name, "size": blob.size}
            for blob in self.container.list_blobs()
        ]
    
    def delete(self, doc_id: str) -> bool:
        logger.warning("Azure delete not fully implemented in demo")
        return False


class GCSStorage(StorageProvider):
    """Google Cloud Storage provider."""
    
    def __init__(self):
        from google.cloud import storage
        self.client = storage.Client()
        self.bucket = self.client.bucket(Config.GCS_BUCKET_NAME)
        logger.info(f"Initialized GCS storage: {Config.GCS_BUCKET_NAME}")
    
    def upload(self, file_data: bytes, filename: str, doc_id: str) -> Dict:
        blob_name = f"documents/{doc_id}/{filename}"
        blob = self.bucket.blob(blob_name)
        blob.upload_from_string(file_data)
        return {
            "provider": "gcs",
            "doc_id": doc_id,
            "bucket": Config.GCS_BUCKET_NAME,
            "blob": blob_name,
            "size": len(file_data),
            "timestamp": datetime.now().isoformat(),
        }
    
    def download(self, doc_id: str) -> Optional[bytes]:
        logger.warning("GCS download not fully implemented in demo")
        return None
    
    def list_files(self) -> List[Dict]:
        return [
            {"name": blob.name, "size": blob.size}
            for blob in self.bucket.list_blobs(prefix="documents/")
        ]
    
    def delete(self, doc_id: str) -> bool:
        logger.warning("GCS delete not fully implemented in demo")
        return False


def get_storage_provider() -> StorageProvider:
    """Factory function to get the configured storage provider."""
    mode = Config.get_storage_mode()
    
    if mode == "s3":
        return S3Storage()
    elif mode == "azure":
        return AzureStorage()
    elif mode == "gcs":
        return GCSStorage()
    else:
        return LocalStorage()

