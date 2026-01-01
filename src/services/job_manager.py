"""
Thread-safe job manager for tracking optimization jobs.
"""
import logging
from dataclasses import dataclass, field
from enum import Enum
from threading import Lock
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class JobStatus(Enum):
    """Possible states for an optimization job."""
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    ERROR = "error"


@dataclass
class Job:
    """Represents an optimization job."""
    id: str
    status: JobStatus = JobStatus.QUEUED
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert job to dictionary for API responses."""
        return {
            "status": self.status.value,
            "result": self.result,
            "error": self.error
        }


class JobManager:
    """
    Thread-safe manager for optimization jobs.
    
    Provides safe concurrent access to job state through locking.
    """
    
    def __init__(self):
        self._jobs: Dict[str, Job] = {}
        self._lock = Lock()
    
    def create(self, job_id: str) -> Job:
        """
        Create a new job with the given ID.
        
        Args:
            job_id: Unique identifier for the job
            
        Returns:
            The newly created Job instance
        """
        with self._lock:
            job = Job(id=job_id)
            self._jobs[job_id] = job
            logger.info(f"Created job {job_id}")
            return job
    
    def get(self, job_id: str) -> Optional[Job]:
        """
        Get a job by ID.
        
        Args:
            job_id: The job identifier
            
        Returns:
            The Job if found, None otherwise
        """
        with self._lock:
            return self._jobs.get(job_id)
    
    def get_dict(self, job_id: str) -> Dict[str, Any]:
        """
        Get job as dictionary for API responses.
        
        Args:
            job_id: The job identifier
            
        Returns:
            Dictionary representation of the job, or error dict if not found
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return {"error": "Not found"}
            return job.to_dict()
    
    def update_status(self, job_id: str, status: JobStatus) -> None:
        """
        Update the status of a job.
        
        Args:
            job_id: The job identifier
            status: The new status
        """
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].status = status
                logger.info(f"Job {job_id} status updated to {status.value}")
    
    def update_result(self, job_id: str, result: Dict[str, Any]) -> None:
        """
        Update or merge the result of a job.
        
        Args:
            job_id: The job identifier
            result: Dictionary of result data to merge
        """
        with self._lock:
            if job_id in self._jobs:
                job = self._jobs[job_id]
                if job.result is None:
                    job.result = result
                else:
                    job.result.update(result)
                logger.debug(f"Job {job_id} result updated")
    
    def set_error(self, job_id: str, error: str) -> None:
        """
        Set an error for a job and mark it as failed.
        
        Args:
            job_id: The job identifier
            error: Error message
        """
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].error = error
                self._jobs[job_id].status = JobStatus.ERROR
                logger.error(f"Job {job_id} failed: {error}")
    
    def mark_done(self, job_id: str) -> None:
        """
        Mark a job as completed.
        
        Args:
            job_id: The job identifier
        """
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].status = JobStatus.DONE
                logger.info(f"Job {job_id} completed")
    
    def exists(self, job_id: str) -> bool:
        """
        Check if a job exists.
        
        Args:
            job_id: The job identifier
            
        Returns:
            True if the job exists
        """
        with self._lock:
            return job_id in self._jobs
    
    def delete(self, job_id: str) -> bool:
        """
        Delete a job.
        
        Args:
            job_id: The job identifier
            
        Returns:
            True if the job was deleted
        """
        with self._lock:
            if job_id in self._jobs:
                del self._jobs[job_id]
                logger.info(f"Job {job_id} deleted")
                return True
            return False


# Global job manager instance
job_manager = JobManager()

