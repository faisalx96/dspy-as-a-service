"""
FastAPI backend for DSPy-as-a-Service.
"""
import logging
import threading
import uuid
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import settings
from src.services import job_manager, JobStatus, get_allowed_models, load_dataset
from backend.dspy_runner import run_dspy_pipeline_sequential

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(title="DSPy Backend")

# Configure CORS with settings
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class StartJobRequest(BaseModel):
    """Request model for starting an optimization job."""
    llm_model_key: str = Field(..., description=f"Allowed: {list(get_allowed_models())}")
    dataset_name: str
    initial_instructions: str = ""
    signature_inputs: list[dict]
    signature_outputs: list[dict]
    column_mapping: dict[str, str]
    eval_metric_label: str = Field(default="Exact match English")
    metric_initial_instructions: Optional[str] = None
    metric_signature_inputs: Optional[list[dict]] = None
    metric_signature_outputs: Optional[list[dict]] = None
    num_threads: int = 4
    optimizer: str = Field(default="COPRO")
    auto: Optional[str] = None
    reflection_minibatch_size: Optional[int] = None
    teacher_lm_label: Optional[str] = None
    dataset_ratio: float = 0.3
    copro_breadth: int = 10
    copro_depth: int = 3


class JobStatusResponse(BaseModel):
    """Response model for job status."""
    status: str
    result: Optional[dict] = None
    error: Optional[str] = None


class DatasetColumnsResponse(BaseModel):
    """Response model for dataset columns."""
    columns: list[str]


@app.get("/dataset/columns", response_model=DatasetColumnsResponse)
def list_columns(dataset_name: str):
    """Get column names for a dataset."""
    logger.info(f"Fetching columns for dataset: {dataset_name}")
    df = load_dataset(dataset_name)
    if df is None or df.empty:
        raise HTTPException(404, "Dataset not found or empty")
    return DatasetColumnsResponse(columns=list(df.columns))


@app.get("/optimize/status/{job_id}")
def status(job_id: str):
    """Get the status of an optimization job."""
    return job_manager.get_dict(job_id)


@app.get("/optimize/result/{job_id}")
def result(job_id: str):
    """Get the result of a completed optimization job."""
    job = job_manager.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job.status != JobStatus.DONE:
        raise HTTPException(409, "Job not done")
    return job.result


@app.get("/optimize/instructions/{job_id}")
def instructions(job_id: str):
    """Get the optimized instructions for a job."""
    return job_manager.get_dict(job_id)


@app.post("/optimize/start")
def start_job(req: StartJobRequest):
    """Start a new optimization job."""
    job_id = str(uuid.uuid4())
    job_manager.create(job_id)
    logger.info(f"Starting optimization job: {job_id}")

    def run():
        try:
            job_manager.update_status(job_id, JobStatus.RUNNING)
            
            # Step 1: Compute baseline
            logger.info(f"Job {job_id}: Computing baseline")
            baseline_results = run_dspy_pipeline_sequential(req, step="baseline")

            baseline_score = baseline_results["baseline_score"]
            optimizer = baseline_results["optimizer"]

            job_manager.update_result(job_id, {
                "baseline_score": baseline_score,
                "dataset_size": baseline_results["dataset_size"],
                "train_size": baseline_results["train_size"],
                "test_size": baseline_results["test_size"],
                "model_used": baseline_results["model_used"],
                "optimizer": optimizer,
                "baseline_correct_examples": baseline_results.get("baseline_correct_examples", []),
                "baseline_wrong_examples": baseline_results.get("baseline_wrong_examples", [])
            })
            
            # Step 2: Compute optimized
            logger.info(f"Job {job_id}: Running optimization with {optimizer}")
            optimized_results = run_dspy_pipeline_sequential(
                req, step="optimize", baseline_score=baseline_score
            )

            if optimizer == "GEPA":
                job_manager.update_result(job_id, {
                    "baseline_score": baseline_score,
                    "teacher_LLM": optimized_results["teacher_LLM"],
                    "optimized_score": optimized_results["optimized_score"],
                    "optimized_instructions": optimized_results["optimized_instructions"],
                    "optimized_correct_examples": optimized_results.get("opt_correct_examples", []),
                    "optimized_wrong_examples": optimized_results.get("opt_wrong_examples", [])
                })
            elif optimizer == "COPRO":
                job_manager.update_result(job_id, {
                    "baseline_score": baseline_score,
                    "copro_breadth": optimized_results["copro_breadth"],
                    "copro_depth": optimized_results["copro_depth"],
                    "optimized_score": optimized_results["optimized_score"],
                    "optimized_instructions": optimized_results["optimized_instructions"],
                    "optimized_correct_examples": optimized_results.get("opt_correct_examples", []),
                    "optimized_wrong_examples": optimized_results.get("opt_wrong_examples", [])
                })
            
            job_manager.mark_done(job_id)
            logger.info(f"Job {job_id}: Completed successfully")

        except Exception as e:
            logger.exception(f"Job {job_id}: Failed with error")
            job_manager.set_error(job_id, str(e))

    threading.Thread(target=run, daemon=True).start()
    return {"job_id": job_id}
