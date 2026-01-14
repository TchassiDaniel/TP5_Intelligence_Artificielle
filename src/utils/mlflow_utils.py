import os
import mlflow
from dotenv import load_dotenv

# Load environment variables from a .env file
load_dotenv()

class MLflowConfig:
    """Centralized configuration for MLflow"""
    
    TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    TRACKING_USERNAME = os.getenv("MLFLOW_TRACKING_USERNAME")
    TRACKING_PASSWORD = os.getenv("MLFLOW_TRACKING_PASSWORD")
    
    # Model name in the Registry
    MODEL_NAME = os.getenv("MODEL_NAME", "tp5_attention_model")
    
    # S3/MinIO configuration for artifacts
    S3_ENDPOINT_URL = os.getenv("MLFLOW_S3_ENDPOINT_URL")
    AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
    AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
    
    @classmethod
    def setup_mlflow(cls):
        """
        Configures MLflow tracking URI and credentials.
        This should be called at the beginning of a script.
        """
        mlflow.set_tracking_uri(cls.TRACKING_URI)
        
        # Set credentials if they exist
        if cls.TRACKING_USERNAME and cls.TRACKING_PASSWORD:
            os.environ['MLFLOW_TRACKING_USERNAME'] = cls.TRACKING_USERNAME
            os.environ['MLFLOW_TRACKING_PASSWORD'] = cls.TRACKING_PASSWORD
        
        # Set S3-compatible storage if configured
        if cls.S3_ENDPOINT_URL:
            os.environ['MLFLOW_S3_ENDPOINT_URL'] = cls.S3_ENDPOINT_URL
            os.environ['MLFLOW_S3_IGNORE_TLS'] = 'true'
            os.environ['AWS_S3_ADDRESSING_STYLE'] = 'path'
        if cls.AWS_ACCESS_KEY_ID:
            os.environ['AWS_ACCESS_KEY_ID'] = cls.AWS_ACCESS_KEY_ID
        if cls.AWS_SECRET_ACCESS_KEY:
            os.environ['AWS_SECRET_ACCESS_KEY'] = cls.AWS_SECRET_ACCESS_KEY
            
        return mlflow

