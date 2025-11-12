"""
Health check endpoints
"""
from fastapi import APIRouter, HTTPException
from typing import Optional

router = APIRouter(tags=["health"])

# Global reference to inference service
_inference_service = None


def set_inference_service(service):
    """Set the global inference service reference"""
    global _inference_service
    _inference_service = service


@router.get("/health")
async def health_check():
    """Health check endpoint"""
    if _inference_service is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    return {
        "status": "healthy" if _inference_service.is_running else "unhealthy",
        "service": "inference-service",
        "models_loaded": _inference_service.models_loaded
    }


@router.get("/ready")
async def readiness_check():
    """Readiness check endpoint"""
    if _inference_service is None or not _inference_service.models_loaded:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    return {
        "status": "ready",
        "models_loaded": _inference_service.models_loaded
    }


@router.get("/stats")
async def get_stats():
    """Get service statistics"""
    if _inference_service is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    return _inference_service.get_stats()
