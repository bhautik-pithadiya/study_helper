from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.v1.endpoints import router
from app.config.settings import settings
from app.config.logging import setup_logging, get_logger

# Configure logging first
setup_logging()
logger = get_logger(__name__)

app = FastAPI(
    title="Llama Q&A API",
    description="FastAPI application with Llama-3.1-nemotron-nano-8B-v1 for Q&A functionality",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

logger.info("FastAPI application initialized")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API router
app.include_router(router, prefix="/api/v1")

@app.get("/")
async def root():
    logger.info("Root endpoint accessed")
    return {"message": "Llama Q&A API is running!", "version": "1.0.0"}

@app.get("/health")
async def health_check():
    logger.debug("Health check endpoint accessed")
    return {"status": "healthy"}

@app.on_event("startup")
async def startup_event():
    """Application startup event handler."""
    logger.info("Application startup initiated")
    logger.info(f"Running in {'DEBUG' if settings.DEBUG else 'PRODUCTION'} mode")
    logger.info(f"Server will start on {settings.HOST}:{settings.PORT}")
    
    # Automatically load the model on startup
    logger.info("Initializing model on startup...")
    try:
        from app.services.llama_service import llama_service
        success = await llama_service.initialize()
        if success:
            logger.info("Model loaded successfully on startup")
        else:
            logger.warning("Failed to load model on startup - model will be loaded on first request")
    except Exception as e:
        logger.error(f"Error loading model on startup: {str(e)}")
        logger.warning("Model will be loaded on first request instead")

@app.on_event("shutdown")
async def shutdown_event():
    """Application shutdown event handler."""
    logger.info("Application shutdown initiated")
    # Unload model if loaded
    from app.services.llama_service import llama_service
    if llama_service.is_model_loaded():
        logger.info("Unloading model on shutdown...")
        await llama_service.unload_model()
    logger.info("Application shutdown complete")

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting server directly via main.py")
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_config=None  # Disable uvicorn's default logging to use our loguru setup
    )