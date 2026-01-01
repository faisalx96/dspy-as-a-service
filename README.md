# DSPy-as-a-Service

A web service for automated prompt optimization using DSPy. This application provides a FastAPI backend and Streamlit frontend for optimizing LLM prompts using COPRO and GEPA optimizers.

## Architecture

```
dspy-as-a-service/
├── src/                          # Shared source code
│   ├── config.py                 # Centralized configuration
│   ├── services/                 # Business logic services
│   │   ├── job_manager.py        # Thread-safe job management
│   │   ├── langfuse_service.py   # Langfuse dataset operations
│   │   └── llm_service.py        # LLM model management
│   ├── dspy_components/          # DSPy-specific code
│   │   ├── metrics/              # Evaluation metrics
│   │   ├── optimizers/           # COPRO and GEPA wrappers
│   │   └── signatures/           # Dynamic signature creation
│   └── utils/                    # Utility functions
├── backend/                      # FastAPI backend
│   └── main.py                   # API endpoints
├── frontend/                     # Streamlit frontend
│   ├── app.py                    # Main entry point
│   └── components/               # UI components
└── .env.example                  # Environment template
```

## Setup

### 1. Environment Configuration

Copy the example environment file and fill in your credentials:

```bash
cp .env.example .env
```

Required environment variables:
- `LLM_URL`: Base URL for your LLM API
- `LLM_API_KEY`: API key for the LLM
- `EMBEDDING_API_KEY`: API key for the embedding service (for cosine similarity)
- `LANGFUSE_SECRET_KEY`: Your Langfuse secret key
- `LANGFUSE_PUBLIC_KEY`: Your Langfuse public key
- `LANGFUSE_HOST`: Langfuse host URL

### 2. Backend Setup

```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 3. Frontend Setup

```bash
cd frontend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the Streamlit app and ensure the Backend URL is set to `http://127.0.0.1:8000`.

## Usage

1. **Select a Model**: Choose the LLM model to use for optimization
2. **Define Signature**: Set up input/output fields and initial instructions
3. **Choose Optimizer**:
   - **COPRO**: Generates instruction candidates and tests them against your metric
   - **GEPA**: Uses evolutionary concepts with reflection for smarter prompt evolution
4. **Load Dataset**: Enter your Langfuse dataset name and load it
5. **Map Columns**: Map dataset columns to your signature fields
6. **Select Metric**: Choose an evaluation metric (Exact Match, LLM Judge, Cosine Similarity)
7. **Start Optimization**: Run the optimization and view results

## Available Models

The following models are configured by default:
- Qwen2.5-72B-Instruct
- gpt-oss-120b
- Llama-4-Maverick-17B-128E-Instruct
- Qwen3-Coder-30B-A3B-Instruct

## Evaluation Metrics

- **Exact Match English**: Standard exact string match
- **Exact Match Arabic**: Exact match with GEPA feedback support
- **LLM Judge**: Uses an LLM to evaluate semantic correctness
- **Cosine Similarity**: Semantic similarity using embeddings

## API Endpoints

- `GET /dataset/columns?dataset_name=<name>`: Get dataset column names
- `POST /optimize/start`: Start an optimization job
- `GET /optimize/status/<job_id>`: Get job status
- `GET /optimize/result/<job_id>`: Get completed job results

## Development

### Project Structure

- `src/config.py`: All configuration managed via Pydantic Settings
- `src/services/`: Business logic separated from API layer
- `backend/main.py`: FastAPI routes only
- `frontend/components/`: Reusable Streamlit components

### Adding New Models

Update the `allowed_models` in `src/config.py` or set via environment:

```python
ALLOWED_MODELS = {
    "display-name": "provider/model-path",
}
```

### Adding New Metrics

Create a new file in `src/dspy_components/metrics/` following the pattern of existing metrics.
