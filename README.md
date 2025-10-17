# FastAPI Llama Q&A Application

A FastAPI application using the Llama-3.1-nemotron-nano-8B-v1 model for question and answer functionality.

## 🏗️ Project Structure

```
app/
├── api/
│   └── v1/
│       └── endpoints/
│           ├── __init__.py              # Aggregate all endpoint routers
│           └── qa_endpoint.py           # Q&A related endpoints
├── config/
│   ├── __init__.py
│   └── settings.py                      # Configuration with environment variables
├── models/
│   ├── __init__.py
│   └── schemas.py                       # Pydantic models for request/response
├── services/
│   ├── __init__.py
│   └── llama_service.py                 # AI model service
└── __init__.py
main.py                                  # FastAPI application entry point
pyproject.toml                           # Poetry configuration and dependencies
requirements.txt                         # Python dependencies (legacy)
.env.example                            # Environment variables example
```

## 🚀 Setup Instructions

### Prerequisites
- Python 3.10+
- CUDA-compatible GPU (recommended for better performance)
- Hugging Face account and API token
- Minimum 8GB RAM (16GB+ recommended for CUDA)

### Option 1: Using Virtual Environment (Recommended)

#### 1. Create Virtual Environment
```bash
python -m venv .venv
```

#### 2. Activate Virtual Environment

**Linux/macOS:**
```bash
source .venv/bin/activate
```

**Windows:**
```bash
.venv\Scripts\activate
```

#### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

**Note:** The project requires updated versions:
- `transformers==4.57.1`
- `torch==2.9.0`
- `huggingface-hub==0.35.3`
- `accelerate==0.25.0` (required for CUDA device mapping)

#### 4. Install Additional Required Packages
```bash
pip install accelerate
```

### Option 2: Using Poetry

#### 1. Install Poetry (if not already installed)
```bash
pip install poetry
```

#### 2. Install Dependencies with Poetry
```bash
poetry install
```

#### 3. Install Additional Dependencies
```bash
poetry add accelerate
```

#### 4. Activate Poetry Environment
```bash
poetry shell
```

### Option 3: Using Conda Environment

#### 1. Environment Setup
If you have a conda environment set up:
```bash
conda activate your_environment_name
```

#### 2. Install Dependencies
```bash
pip install -r requirements.txt
pip install accelerate
```

### 3. Environment Variables

Copy the example environment file and configure it:
```bash
cp .env.example .env
```

Edit `.env` file with your configuration:
```env
# API Configuration
HOST=0.0.0.0
PORT=8000
DEBUG=false

# Model Configuration
MODEL_NAME=llama-3.1-nemotron-nano-8b-v1
MAX_TOKENS=2048
TEMPERATURE=0.7

# Hugging Face Configuration
HF_TOKEN=your_hugging_face_token_here
HF_MODEL_ID=nvidia/llama-3.1-nemotron-nano-8b-v1

# Device Configuration
DEVICE=auto

# Request Configuration
MAX_CONTEXT_LENGTH=4096
REQUEST_TIMEOUT=300
```

### 4. Hugging Face Token

To use the Llama model, you need a Hugging Face token:

1. Go to [Hugging Face](https://huggingface.co/) and create an account
2. Go to Settings > Access Tokens
3. Create a new token with read permissions
4. Add the token to your `.env` file as `HF_TOKEN`
5. Accept the model license at [nvidia/llama-3.1-nemotron-nano-8b-v1](https://huggingface.co/nvidia/llama-3.1-nemotron-nano-8b-v1)

## 🏃‍♂️ Running the Application

### Using Virtual Environment (Recommended)

#### 1. Activate Environment
```bash
source .venv/bin/activate  # Linux/macOS
# or
.venv\Scripts\activate     # Windows
```

#### 2. Run Application
**Development Mode (with auto-reload):**
```bash
python main.py
# or
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

**Production Mode:**
```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

### Using Poetry

#### Development Mode
```bash
poetry run dev
# Or manually:
poetry run uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

#### Production Mode
```bash
poetry run start
# Or manually:
poetry run uvicorn main:app --host 0.0.0.0 --port 8000
```

#### Using Poetry Shell
```bash
poetry shell
python main.py
# Or use uvicorn directly:
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Direct Execution
```bash
python main.py
```

## 📚 API Documentation

Once the application is running, you can access:

- **API Documentation (Swagger)**: http://localhost:8000/docs
- **Alternative Documentation (ReDoc)**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/health

## 🔗 API Endpoints

### Question & Answer

**POST** `/api/v1/qa/ask`
- Submit a question to get an AI-generated answer
- Request body:
  ```json
  {
    "question": "What is the capital of France?",
    "context": "Optional context",
    "max_tokens": 100,
    "temperature": 0.7
  }
  ```

**GET** `/api/v1/qa/health`
- Check if the AI model is loaded and ready

**POST** `/api/v1/qa/initialize`
- Manually initialize the AI model

**POST** `/api/v1/qa/unload`
- Unload the AI model to free memory

## 🛠️ Usage Examples

### Using curl

```bash
# Ask a question
curl -X POST "http://localhost:8000/api/v1/qa/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is artificial intelligence?",
    "max_tokens": 200,
    "temperature": 0.7
  }'

# Check model health
curl -X GET "http://localhost:8000/api/v1/qa/health"
```

### Using Python requests

```python
import requests

# Ask a question
response = requests.post(
    "http://localhost:8000/api/v1/qa/ask",
    json={
        "question": "Explain quantum computing in simple terms",
        "max_tokens": 300,
        "temperature": 0.8
    }
)

print(response.json())
```

## ⚙️ Configuration

The application uses environment variables for configuration. Key settings:

- `HOST`: Server host (default: 0.0.0.0)
- `PORT`: Server port (default: 8000)
- `DEBUG`: Enable debug mode (default: false)
- `HF_TOKEN`: Hugging Face API token (required)
- `DEVICE`: Computation device (auto/cpu/cuda)
- `MAX_TOKENS`: Maximum tokens to generate
- `TEMPERATURE`: Response randomness (0.0-2.0)

## 🚨 Requirements

### System Requirements
- Python 3.10+
- CUDA-compatible GPU (recommended for better performance)
- Hugging Face account and API token
- Minimum 8GB RAM (16GB+ recommended for CUDA)
- 4GB+ available disk space for model caching

### Key Dependencies
- `transformers==4.57.1` (latest version with improved model support)
- `torch==2.9.0` (updated for compatibility)
- `huggingface-hub==0.35.3` (enhanced model handling)
- `accelerate==0.25.0` (required for GPU device mapping)
- `fastapi==0.104.1`
- `uvicorn[standard]==0.24.0`

## 🔧 Troubleshooting

### Common Issues

#### 1. ModelWrapper Enum Error (FIXED ✅)
**Error:** `data did not match any variant of untagged enum ModelWrapper`

**Solution:** This was caused by corrupted Hugging Face cache. The fix includes:
- Automatic cache validation and cleanup
- Updated transformers library (4.57.1)
- Enhanced error handling with retry logic

#### 2. Missing Accelerate Library
**Error:** `Using device_map requires accelerate`

**Solution:**
```bash
pip install accelerate
# or
poetry add accelerate
```

#### 3. PyTorch Compatibility Issues
**Error:** `module 'torch.utils._pytree' has no attribute 'register_pytree_node'`

**Solution:** Update PyTorch to version 2.9.0:
```bash
pip install --upgrade torch
```

#### 4. Model Loading Fails
**Common causes and solutions:**
- **Invalid HF Token**: Verify your Hugging Face token in `.env`
- **Insufficient Memory**: Use CPU mode or reduce `MAX_TOKENS`
- **Network Issues**: Check internet connection for model download
- **License Issues**: Accept model license on Hugging Face

#### 5. CUDA Out of Memory
**Solutions:**
```bash
# Use CPU mode
DEVICE=cpu

# Reduce context length
MAX_CONTEXT_LENGTH=2048
MAX_TOKENS=1024
```

#### 6. Slow Model Loading
**Solutions:**
- Use GPU acceleration if available
- Clear Hugging Face cache if corrupted:
```bash
rm -rf ~/.cache/huggingface/hub/models--nvidia--llama-3.1-nemotron-nano-8b-v1
```

### Enhanced Error Handling Features

The application now includes:
- **Model availability validation** before loading
- **Automatic retry logic** (3 attempts with exponential backoff)
- **Comprehensive logging** with structured error contexts
- **Graceful failure handling** with informative error messages

### Memory Management

The model can be manually loaded/unloaded:
```bash
# Initialize model
curl -X POST "http://localhost:8000/api/v1/qa/initialize"

# Unload model to free memory
curl -X POST "http://localhost:8000/api/v1/qa/unload"
```

### Cache Management

Clear corrupted cache:
```bash
# Find cache location
python -c "from huggingface_hub import HfApi; print(HfApi().cache_dir)"

# Remove specific model cache
rm -rf ~/.cache/huggingface/hub/models--nvidia--llama-3.1-nemotron-nano-8b-v1
```

## 🔧 Development with Poetry

### Adding Dependencies
```bash
poetry add package-name
```

### Adding Development Dependencies
```bash
poetry add --group dev package-name
```

### Updating Dependencies
```bash
poetry update
```

### Running Tests (when available)
```bash
poetry run pytest
```

### Building the Package
```bash
poetry build
```

### Poetry Commands Summary
```bash
poetry install          # Install dependencies
poetry shell            # Activate virtual environment
poetry run <command>     # Run command in virtual environment
poetry add <package>     # Add dependency
poetry remove <package>  # Remove dependency
poetry show              # Show installed packages
poetry env info          # Show environment information
```

## 🔄 Recent Updates

### Version 2.0 - Model Loading Fixes
- ✅ Fixed ModelWrapper enum serialization errors
- ✅ Updated transformers to v4.57.1 for better model support
- ✅ Added automatic model availability validation
- ✅ Implemented retry logic with exponential backoff
- ✅ Enhanced error logging and debugging
- ✅ Improved memory management
- ✅ Added accelerate library support for GPU device mapping

### Breaking Changes
- Requires `accelerate` library for CUDA device mapping
- Updated minimum PyTorch version to 2.9.0
- Enhanced environment variable validation

## 📋 Quick Start Checklist

1. ✅ Python 3.10+ installed
2. ✅ Virtual environment created and activated
3. ✅ Dependencies installed from requirements.txt
4. ✅ `accelerate` library installed
5. ✅ Hugging Face token configured in `.env`
6. ✅ Model license accepted on Hugging Face
7. ✅ Sufficient memory available (8GB+ RAM)

## 📝 License

This project uses the Llama-3.1-nemotron model which has specific licensing terms. Please review the model license on Hugging Face before use.