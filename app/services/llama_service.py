import asyncio
from typing import Optional, Dict, Any, AsyncGenerator
from datetime import datetime
import time
import uuid

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from huggingface_hub import HfApi
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError as e:
    TRANSFORMERS_AVAILABLE = False
    import sys
    print(f"ML dependencies import failed: {e}", file=sys.stderr)

from app.config.settings import settings
from app.config.logging import get_logger, log_model_event, log_performance, log_error_with_context

logger = get_logger(__name__)


class LlamaService:
    """Service for handling Llama model interactions with optional quantization."""

    def __init__(self, quantize: bool = False):
        self.model = None
        self.tokenizer = None
        self.model_loaded = False
        self._loading = False
        self._retry_count = 0
        self._max_retries = 3
        self.quantize = quantize  # ✅ New flag
        self.sessions: Dict[str, Dict[str, Any]] = {}  # Session management

    async def _validate_model_availability(self) -> bool:
        try:
            api = HfApi()
            model_info = api.model_info(settings.HF_MODEL_ID, token=settings.HF_TOKEN)
            logger.info(f"Model validated: {settings.HF_MODEL_ID} (id: {model_info.id})")
            return True
        except Exception as e:
            log_error_with_context(e, "model_validation", model_id=settings.HF_MODEL_ID)
            return False

    async def initialize(self) -> bool:
        if self.model_loaded:
            return True

        if self._loading:
            while self._loading:
                await asyncio.sleep(0.1)
            return self.model_loaded

        self._loading = True

        try:
            if not TRANSFORMERS_AVAILABLE:
                log_error_with_context(
                    ImportError("Transformers not available"),
                    "model_initialization",
                    model_id=settings.HF_MODEL_ID
                )
                self._loading = False
                return False

            logger.info("Validating model availability...")
            if not await self._validate_model_availability():
                logger.error("Model validation failed")
                self._loading = False
                return False

            return await self._initialize_with_retry()

        except Exception as e:
            log_error_with_context(
                e,
                "model_initialization",
                model_id=settings.HF_MODEL_ID,
                retry_count=self._retry_count
            )
            self.model_loaded = False
        finally:
            self._loading = False

        return self.model_loaded

    async def _initialize_with_retry(self) -> bool:
        for attempt in range(self._max_retries):
            self._retry_count = attempt + 1
            try:
                logger.info(f"Model initialization attempt {self._retry_count}/{self._max_retries}")

                log_model_event("initialize_start", settings.HF_MODEL_ID, attempt=self._retry_count)

                # --- Load tokenizer ---
                logger.info("Loading tokenizer...")
                tokenizer_start = time.time()
                self.tokenizer = AutoTokenizer.from_pretrained(
                    settings.HF_MODEL_ID,
                    token=settings.HF_TOKEN,
                    trust_remote_code=True
                )
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                log_performance("tokenizer_loading", time.time() - tokenizer_start)

                device = "cuda" if torch.cuda.is_available() else "cpu"
                logger.info(f"Using device: {device}")

                # --- Quantization setup ---
                model_kwargs = {
                    "trust_remote_code": True,
                    "token": settings.HF_TOKEN
                }

                if self.quantize:
                    logger.info("🔧 Loading model with 4-bit quantization...")
                    model_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4",
                        llm_int8_enable_fp32_cpu_offload=True
                    )
                    model_kwargs["device_map"] = "auto"
                else:
                    model_kwargs["torch_dtype"] = torch.float16 if device == "cuda" else torch.float32

                # --- Load model ---
                model_start = time.time()
                self.model = AutoModelForCausalLM.from_pretrained(settings.HF_MODEL_ID, **model_kwargs)

                if not self.quantize:
                    self.model.to(device)
                log_performance("model_loading", time.time() - model_start)

                self.model_loaded = True
                log_model_event("initialize_complete", settings.HF_MODEL_ID, attempt=self._retry_count)
                return True

            except Exception as e:
                logger.error(f"Model init attempt {self._retry_count} failed: {e}")
                if attempt < self._max_retries - 1:
                    await asyncio.sleep((attempt + 1) * 2)
                else:
                    log_error_with_context(
                        e,
                        "model_initialization_final_failure",
                        model_id=settings.HF_MODEL_ID,
                        total_attempts=self._max_retries
                    )
                    raise

        return False

    def create_session(self) -> str:
        """Create a new session and return session_id."""
        session_id = str(uuid.uuid4())
        self.sessions[session_id] = {
            "created_at": datetime.utcnow(),
            "last_used": datetime.utcnow(),
            "conversation_history": []
        }
        logger.info(f"Created new session: {session_id}")
        return session_id

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get session data by session_id."""
        session = self.sessions.get(session_id)
        if session:
            session["last_used"] = datetime.utcnow()
        return session

    def cleanup_expired_sessions(self, max_age_hours: int = 24) -> int:
        """Remove sessions older than max_age_hours. Returns count of cleaned sessions."""
        current_time = datetime.utcnow()
        expired_sessions = []
        
        for session_id, session_data in self.sessions.items():
            age = (current_time - session_data["last_used"]).total_seconds() / 3600
            if age > max_age_hours:
                expired_sessions.append(session_id)
        
        for session_id in expired_sessions:
            del self.sessions[session_id]
        
        if expired_sessions:
            logger.info(f"Cleaned up {len(expired_sessions)} expired sessions")
        
        return len(expired_sessions)

    async def generate_answer(
        self,
        question: str,
        context: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        session_id: Optional[str] = None
    ) -> Dict[str, Any]:
        if not self.model_loaded:
            await self.initialize()

        if not self.model_loaded:
            raise RuntimeError("Model not loaded")

        start_time = time.time()
        
        # Handle session management
        if session_id:
            session = self.get_session(session_id)
            if not session:
                session_id = self.create_session()
                session = self.get_session(session_id)
        else:
            session_id = self.create_session()
            session = self.get_session(session_id)

        prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:" if context else f"Question: {question}\n\nAnswer:"

        max_tokens = max_tokens or settings.MAX_TOKENS
        temperature = temperature or settings.TEMPERATURE

        try:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=settings.MAX_CONTEXT_LENGTH - max_tokens
            )
            logger.info(f"Generated response: {inputs['input_ids']}")
            
            # Store input tokens count before moving to device
            input_tokens_count = len(inputs["input_ids"][0])
            
            # Keep original input_ids separately
            input_ids = inputs["input_ids"]

            # Move tensors to device
            device = next(self.model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            input_ids = input_ids.to(device)

            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1
                )

            # Decode only the newly generated tokens
            new_tokens = outputs[0][input_ids.shape[1]:]
            response = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            # @ debug log
            logger.debug(f"Generated response: {response}")

            # Store in session history
            session["conversation_history"].append({
                "question": question,
                "answer": response,
                "timestamp": datetime.utcnow(),
                "context": context
            })

            return {
                "answer": response,
                "session_id": session_id,
                "metadata": {
                    "tokens_used": len(outputs[0]) - input_tokens_count,
                    "temperature": temperature,
                    "processing_time": round(time.time() - start_time, 2),
                    "prompt_tokens": input_tokens_count
                }
            }

        except Exception as e:
            log_error_with_context(
                e,
                "generate_answer",
                question_length=len(question),
                context_length=len(context) if context else 0,
                max_tokens=max_tokens,
                temperature=temperature
            )
            raise RuntimeError(f"Failed to generate answer: {e}")

    async def generate_answer_stream(
        self,
        question: str,
        context: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        session_id: Optional[str] = None
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Stream tokens as they are generated."""
        if not self.model_loaded:
            await self.initialize()

        if not self.model_loaded:
            raise RuntimeError("Model not loaded")

        start_time = time.time()
        
        # Handle session management
        if session_id:
            session = self.get_session(session_id)
            if not session:
                session_id = self.create_session()
                session = self.get_session(session_id)
        else:
            session_id = self.create_session()
            session = self.get_session(session_id)

        prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:" if context else f"Question: {question}\n\nAnswer:"

        max_tokens = max_tokens or settings.MAX_TOKENS
        temperature = temperature or settings.TEMPERATURE

        try:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=settings.MAX_CONTEXT_LENGTH - max_tokens
            )
            
            # Store input tokens count before moving to device
            input_tokens_count = len(inputs["input_ids"][0])
            
            # Keep original input_ids separately
            input_ids = inputs["input_ids"]

            # Move tensors to device
            device = next(self.model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            input_ids = input_ids.to(device)

            # First yield session info
            yield {
                "type": "session",
                "session_id": session_id,
                "prompt_tokens": input_tokens_count
            }

            full_response = ""
            token_count = 0
            
            # Generate response with streaming
            with torch.no_grad():
                # Use generate with do_sample=True for streaming-like behavior
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                    return_dict_in_generate=True,
                    output_scores=True
                )

            # Decode only the newly generated tokens
            new_tokens = outputs.sequences[0][input_ids.shape[1]:]
            response = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            
            # Simulate streaming by splitting response into chunks
            words = response.split()
            chunk_size = max(1, len(words) // 10)  # Divide into ~10 chunks
            
            for i in range(0, len(words), chunk_size):
                chunk_words = words[i:i + chunk_size]
                chunk = " ".join(chunk_words)
                full_response += chunk + (" " if i + chunk_size < len(words) else "")
                token_count += len(chunk_words)
                
                yield {
                    "type": "token",
                    "content": chunk + (" " if i + chunk_size < len(words) else ""),
                    "tokens_so_far": token_count
                }
                
                # Small delay to simulate realistic streaming
                await asyncio.sleep(0.1)

            # Store in session history
            session["conversation_history"].append({
                "question": question,
                "answer": full_response.strip(),
                "timestamp": datetime.utcnow(),
                "context": context
            })

            # Final yield with completion info
            yield {
                "type": "complete",
                "session_id": session_id,
                "full_response": full_response.strip(),
                "metadata": {
                    "tokens_used": len(new_tokens),
                    "temperature": temperature,
                    "processing_time": round(time.time() - start_time, 2),
                    "prompt_tokens": input_tokens_count
                }
            }

        except Exception as e:
            log_error_with_context(
                e,
                "generate_answer_stream",
                question_length=len(question),
                context_length=len(context) if context else 0,
                max_tokens=max_tokens,
                temperature=temperature
            )
            yield {
                "type": "error",
                "error": f"Failed to generate answer: {e}"
            }

    def is_model_loaded(self) -> bool:
        return self.model_loaded

    async def unload_model(self):
        if self.model:
            del self.model
            self.model = None
        if self.tokenizer:
            del self.tokenizer
            self.tokenizer = None
        self.model_loaded = False
        if TRANSFORMERS_AVAILABLE and torch.cuda.is_available():
            torch.cuda.empty_cache()
        log_model_event("unload_complete", settings.HF_MODEL_ID)


# ✅ Example usage with quantization:
llama_service = LlamaService(quantize=True)
# llama_service = LlamaService()
