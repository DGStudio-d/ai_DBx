"""
API routes for inference service
"""
from .health import router as health_router
from .predict import router as predict_router
from .batch import router as batch_router
from .analyze import router as analyze_router

__all__ = ['health_router', 'predict_router', 'batch_router', 'analyze_router']
