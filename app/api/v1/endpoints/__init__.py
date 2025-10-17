"""Aggregated router for all API endpoints."""

from fastapi import APIRouter
from .qa_endpoint import router as qa_router

# Create main router that aggregates all endpoint routers
router = APIRouter()

# Include all endpoint routers with their prefixes and tags
router.include_router(
    qa_router, 
    prefix="/qa", 
    tags=["Question & Answer"]
)