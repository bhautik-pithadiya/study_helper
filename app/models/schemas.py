from typing import Optional, List, Dict, Any, Union
from pydantic import BaseModel, Field
from datetime import datetime


class QuestionRequest(BaseModel):
    """Request model for Q&A endpoint."""
    
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The question to ask the AI model"
    )
    context: Optional[str] = Field(
        None,
        max_length=4000,
        description="Optional context to provide with the question"
    )
    max_tokens: Optional[int] = Field(
        None,
        ge=1,
        le=4096,
        description="Maximum number of tokens to generate"
    )
    temperature: Optional[float] = Field(
        None,
        ge=0.0,
        le=2.0,
        description="Temperature for response generation"
    )
    session_id: Optional[str] = Field(
        None,
        description="Session ID for conversation continuity"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "question": "What is the capital of France?",
                "context": "I'm learning about European geography",
                "max_tokens": 100,
                "temperature": 0.7,
                "session_id": "123e4567-e89b-12d3-a456-426614174000"
            }
        }


class QuestionResponse(BaseModel):
    """Response model for Q&A endpoint."""
    
    question: str = Field(..., description="The original question")
    answer: str = Field(..., description="The AI-generated answer")
    model: str = Field(..., description="The model used for generation")
    session_id: str = Field(..., description="Session ID for conversation continuity")
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="When the response was generated"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        None,
        description="Additional metadata about the response"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "question": "What is the capital of France?",
                "answer": "The capital of France is Paris.",
                "model": "llama-3.1-nemotron-nano-8b-v1",
                "session_id": "123e4567-e89b-12d3-a456-426614174000",
                "timestamp": "2023-10-16T09:30:00Z",
                "metadata": {
                    "tokens_used": 85,
                    "temperature": 0.7,
                    "processing_time": 1.23
                }
            }
        }


class StreamToken(BaseModel):
    """Model for streaming token responses."""
    
    type: str = Field(..., description="Type of stream message (session, token, complete, error)")
    content: Optional[str] = Field(None, description="Token content")
    session_id: Optional[str] = Field(None, description="Session ID")
    tokens_so_far: Optional[int] = Field(None, description="Number of tokens generated so far")
    prompt_tokens: Optional[int] = Field(None, description="Number of prompt tokens")
    full_response: Optional[str] = Field(None, description="Complete response (only in complete type)")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")
    error: Optional[str] = Field(None, description="Error message (only in error type)")
    
    class Config:
        json_schema_extra = {
            "example": {
                "type": "token",
                "content": "The capital",
                "session_id": "123e4567-e89b-12d3-a456-426614174000",
                "tokens_so_far": 2
            }
        }


class SessionInfo(BaseModel):
    """Model for session information."""
    
    session_id: str = Field(..., description="Session ID")
    created_at: datetime = Field(..., description="When the session was created")
    last_used: datetime = Field(..., description="When the session was last used")
    conversation_count: int = Field(..., description="Number of conversations in this session")
    
    class Config:
        json_schema_extra = {
            "example": {
                "session_id": "123e4567-e89b-12d3-a456-426614174000",
                "created_at": "2023-10-16T09:30:00Z",
                "last_used": "2023-10-16T09:35:00Z",
                "conversation_count": 3
            }
        }


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""
    
    status: str = Field(..., description="Health status")
    model_loaded: bool = Field(..., description="Whether the AI model is loaded")
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Health check timestamp"
    )
    
    class Config:
        protected_namespaces = ()
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "model_loaded": True,
                "timestamp": "2023-10-16T09:30:00Z"
            }
        }


class ErrorResponse(BaseModel):
    """Response model for error cases."""
    
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Error timestamp"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "error": "Model not available",
                "detail": "The AI model could not be loaded or is not responding",
                "timestamp": "2023-10-16T09:30:00Z"
            }
        }