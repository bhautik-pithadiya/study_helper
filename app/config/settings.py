import os
from typing import Optional
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # API Configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True
    
    # Model Configuration
    MODEL_NAME: str = "llama-3.1-nemotron-nano-8b-v1"
    MODEL_PATH: Optional[str] = None
    MAX_TOKENS: int = 2048
    TEMPERATURE: float = 0.7
    
    # Hugging Face Configuration
    HF_TOKEN: Optional[str] = None
    HF_MODEL_ID: str = "nvidia/llama-3.1-nemotron-nano-8b-v1"
    
    # Device Configuration
    DEVICE: str = "auto"  # auto, cpu, cuda
    
    # Request Configuration
    MAX_CONTEXT_LENGTH: int = 4096
    REQUEST_TIMEOUT: int = 300
    
    # Logging Configuration
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}"
    LOG_ROTATION: str = "10 MB"
    LOG_RETENTION: str = "7 days"
    LOG_COMPRESSION: str = "gz"
    LOG_FILE: Optional[str] = "logs/app.log"
    
    class Config:
        env_file = ".env"
        case_sensitive = True


# Create global settings instance
settings = Settings()