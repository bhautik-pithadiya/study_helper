"""Loguru logging configuration for the application."""

import sys
from pathlib import Path
from typing import Optional
from loguru import logger

from .settings import settings


def setup_logging(log_level: Optional[str] = None) -> None:
    """
    Configure Loguru logging with custom settings.
    
    Args:
        log_level: Override the default log level from settings
    """
    # Remove default handler
    logger.remove()
    
    # Get log level from parameter or settings
    level = log_level or settings.LOG_LEVEL
    
    # Add console handler with colored output
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=level,
        colorize=True,
        backtrace=True,
        diagnose=True
    )
    
    # Add file handler if log file is specified
    if settings.LOG_FILE:
        log_path = Path(settings.LOG_FILE)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.add(
            settings.LOG_FILE,
            format=settings.LOG_FORMAT,
            level=level,
            rotation=settings.LOG_ROTATION,
            retention=settings.LOG_RETENTION,
            compression=settings.LOG_COMPRESSION,
            backtrace=True,
            diagnose=True,
            enqueue=True  # Makes logging thread-safe
        )
    
    # Log the configuration
    logger.info(f"Logging configured with level: {level}")
    if settings.LOG_FILE:
        logger.info(f"Log file: {settings.LOG_FILE}")


def get_logger(name: str = None):
    """
    Get a logger instance with the specified name.
    
    Args:
        name: Logger name (usually __name__)
    
    Returns:
        Logger instance
    """
    if name:
        return logger.bind(name=name)
    return logger


def log_model_event(event_type: str, model_name: str, **kwargs):
    """
    Log model-related events with structured data.
    
    Args:
        event_type: Type of event (initialize, load, unload, etc.)
        model_name: Name of the model
        **kwargs: Additional event data
    """
    logger.bind(
        event_type=event_type,
        model_name=model_name,
        **kwargs
    ).info(f"Model {event_type}: {model_name}")


def log_performance(operation: str, duration: float, **kwargs):
    """
    Log performance metrics.
    
    Args:
        operation: Name of the operation
        duration: Duration in seconds
        **kwargs: Additional performance data
    """
    logger.bind(
        operation=operation,
        duration=duration,
        **kwargs
    ).info(f"Performance - {operation}: {duration:.2f}s")


def log_error_with_context(error: Exception, context: str, **kwargs):
    """
    Log errors with additional context.
    
    Args:
        error: The exception that occurred
        context: Context where the error occurred
        **kwargs: Additional context data
    """
    logger.bind(
        error_type=type(error).__name__,
        context=context,
        **kwargs
    ).error(f"Error in {context}: {str(error)}")