from fastapi import APIRouter, HTTPException, status
from fastapi.responses import JSONResponse, StreamingResponse
from typing import Dict, Any
import json
import asyncio

from app.models.schemas import (
    QuestionRequest,
    QuestionResponse,
    ErrorResponse,
    HealthResponse,
    StreamToken,
    SessionInfo
)
from app.services.llama_service import llama_service
from app.config.settings import settings
from app.config.logging import get_logger

logger = get_logger(__name__)

router = APIRouter()


@router.post(
    "/ask",
    response_model=QuestionResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse}
    },
    summary="Ask a question to the AI model",
    description="Submit a question to get an AI-generated answer using Llama model"
)
async def ask_question(request: QuestionRequest) -> QuestionResponse:
    """
    Ask a question to the AI model and get an answer.
    
    - **question**: The question you want to ask (required)
    - **context**: Optional context to provide with the question
    - **max_tokens**: Maximum number of tokens to generate (optional)
    - **temperature**: Temperature for response generation (optional)
    - **session_id**: Session ID for conversation continuity (optional)
    """
    try:
        logger.info(f"Received question: {request.question[:100]}...")
        
        # Generate answer using the Llama service with session support
        result = await llama_service.generate_answer(
            question=request.question,
            context=request.context,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            session_id=request.session_id
        )
        
        # Create response
        response = QuestionResponse(
            question=request.question,
            answer=result["answer"],
            model=settings.MODEL_NAME,
            session_id=result["session_id"],
            metadata=result.get("metadata", {})
        )
        
        logger.info(f"Question answered successfully for session: {result['session_id']}")
        return response
        
    except RuntimeError as e:
        logger.error(f"Runtime error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"AI model is not available: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}"
        )


@router.post(
    "/ask/stream",
    responses={
        200: {"description": "Streaming response"},
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse}
    },
    summary="Ask a question with streaming response",
    description="Submit a question to get an AI-generated answer with streaming tokens using Server-Sent Events (SSE)"
)
async def ask_question_stream(request: QuestionRequest):
    """
    Ask a question to the AI model and get a streaming answer.
    
    - **question**: The question you want to ask (required)
    - **context**: Optional context to provide with the question
    - **max_tokens**: Maximum number of tokens to generate (optional)
    - **temperature**: Temperature for response generation (optional)
    - **session_id**: Session ID for conversation continuity (optional)
    
    Returns Server-Sent Events (SSE) stream with tokens as they are generated.
    """
    try:
        logger.info(f"Received streaming question: {request.question[:100]}...")
        
        async def generate_stream():
            try:
                async for chunk in llama_service.generate_answer_stream(
                    question=request.question,
                    context=request.context,
                    max_tokens=request.max_tokens,
                    temperature=request.temperature,
                    session_id=request.session_id
                ):
                    # Format as Server-Sent Event
                    json_data = json.dumps(chunk, default=str)
                    yield f"data: {json_data}\n\n"
                    
                # Send final event to indicate stream completion
                yield "data: [DONE]\n\n"
                
            except Exception as e:
                logger.error(f"Streaming error: {str(e)}")
                error_data = json.dumps({
                    "type": "error",
                    "error": f"Streaming failed: {str(e)}"
                })
                yield f"data: {error_data}\n\n"
        
        return StreamingResponse(
            generate_stream(),
            media_type="text/plain",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "Content-Type": "text/event-stream"
            }
        )
        
    except Exception as e:
        logger.error(f"Stream setup error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to setup streaming: {str(e)}"
        )


@router.get(
    "/sessions/{session_id}",
    response_model=SessionInfo,
    responses={
        404: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Get session information",
    description="Retrieve information about a specific session"
)
async def get_session_info(session_id: str) -> SessionInfo:
    """Get information about a specific session."""
    try:
        session = llama_service.get_session(session_id)
        if not session:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session {session_id} not found"
            )
        
        return SessionInfo(
            session_id=session_id,
            created_at=session["created_at"],
            last_used=session["last_used"],
            conversation_count=len(session["conversation_history"])
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Session info error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get session info: {str(e)}"
        )


@router.post(
    "/sessions/cleanup",
    responses={
        200: {"description": "Sessions cleaned up successfully"},
        500: {"model": ErrorResponse}
    },
    summary="Clean up expired sessions",
    description="Remove sessions that haven't been used for more than 24 hours"
)
async def cleanup_sessions(max_age_hours: int = 24) -> Dict[str, Any]:
    """Clean up expired sessions."""
    try:
        cleaned_count = llama_service.cleanup_expired_sessions(max_age_hours)
        return {
            "message": f"Cleaned up {cleaned_count} expired sessions",
            "cleaned_sessions": cleaned_count,
            "max_age_hours": max_age_hours
        }
        
    except Exception as e:
        logger.error(f"Session cleanup error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Session cleanup failed: {str(e)}"
        )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check AI model health",
    description="Check if the AI model is loaded and ready to answer questions"
)
async def check_health() -> HealthResponse:
    """Check the health status of the AI model."""
    try:
        model_loaded = llama_service.is_model_loaded()
        
        return HealthResponse(
            status="healthy" if model_loaded else "model_not_loaded",
            model_loaded=model_loaded
        )
        
    except Exception as e:
        logger.error(f"Health check error: {str(e)}")
        return HealthResponse(
            status="error",
            model_loaded=False
        )


@router.post(
    "/initialize",
    responses={
        200: {"description": "Model initialized successfully"},
        500: {"model": ErrorResponse}
    },
    summary="Initialize AI model",
    description="Manually initialize the AI model (usually done automatically on first request)"
)
async def initialize_model() -> Dict[str, Any]:
    """Initialize the AI model manually."""
    try:
        logger.info("Manual model initialization requested")
        
        success = await llama_service.initialize()
        
        if success:
            return {
                "message": "Model initialized successfully",
                "model": settings.MODEL_NAME,
                "status": "ready"
            }
        else:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to initialize model"
            )
            
    except Exception as e:
        logger.error(f"Model initialization error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model initialization failed: {str(e)}"
        )


@router.post(
    "/unload",
    responses={
        200: {"description": "Model unloaded successfully"},
        500: {"model": ErrorResponse}
    },
    summary="Unload AI model",
    description="Unload the AI model to free memory"
)
async def unload_model() -> Dict[str, Any]:
    """Unload the AI model to free memory."""
    try:
        logger.info("Manual model unload requested")
        
        await llama_service.unload_model()
        
        return {
            "message": "Model unloaded successfully",
            "status": "unloaded"
        }
        
    except Exception as e:
        logger.error(f"Model unload error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model unload failed: {str(e)}"
        )