"""
Batch prediction endpoints
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any

router = APIRouter(tags=["batch"])

# Global reference to inference service
_inference_service = None


def set_inference_service(service):
    """Set the global inference service reference"""
    global _inference_service
    _inference_service = service


class BatchPredictionRequest(BaseModel):
    """Request model for batch prediction"""
    logs: List[Dict[str, Any]]


class BatchPredictionResponse(BaseModel):
    """Response model for batch prediction"""
    total: int
    successful: int
    failed: int
    results: List[Dict[str, Any]]


@router.post("/batch/predict", response_model=BatchPredictionResponse)
async def batch_predict(request: BatchPredictionRequest):
    """
    Perform inference on multiple logs
    
    Args:
        request: Batch prediction request with multiple logs
        
    Returns:
        Batch prediction results
    """
    if _inference_service is None or not _inference_service.models_loaded:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    results = []
    successful = 0
    failed = 0
    
    for log_data in request.logs:
        try:
            log_id = log_data.get('log_id', 'unknown')
            
            # Preprocess
            features = _inference_service.preprocess_log(log_data)
            if features is None:
                failed += 1
                results.append({
                    "log_id": log_id,
                    "status": "failed",
                    "error": "Preprocessing failed"
                })
                continue
            
            # Predict
            prediction = _inference_service.predict(features)
            if prediction is None:
                failed += 1
                results.append({
                    "log_id": log_id,
                    "status": "failed",
                    "error": "Prediction failed"
                })
                continue
            
            # Add log_id
            prediction['log_id'] = log_id
            prediction['status'] = "success"
            
            # Store results
            _inference_service._store_results(log_id, prediction)
            
            results.append(prediction)
            successful += 1
            
        except Exception as e:
            failed += 1
            results.append({
                "log_id": log_data.get('log_id', 'unknown'),
                "status": "failed",
                "error": str(e)
            })
    
    return {
        "total": len(request.logs),
        "successful": successful,
        "failed": failed,
        "results": results
    }


@router.get("/batch/status")
async def batch_status():
    """Get batch processing status"""
    if _inference_service is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    stats = _inference_service.get_stats()
    
    return {
        "is_running": stats['is_running'],
        "models_loaded": stats['models_loaded'],
        "metrics": stats['metrics']
    }
