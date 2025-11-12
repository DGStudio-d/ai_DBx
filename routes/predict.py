"""
Prediction endpoints
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, Optional

router = APIRouter(tags=["predict"])

# Global reference to inference service
_inference_service = None


def set_inference_service(service):
    """Set the global inference service reference"""
    global _inference_service
    _inference_service = service


class PredictionRequest(BaseModel):
    """Request model for single prediction"""
    log_id: str
    log_data: Dict[str, Any]
    source: Optional[str] = "api"


class PredictionResponse(BaseModel):
    """Response model for prediction"""
    log_id: str
    timestamp: str
    ensemble: Dict[str, Any]
    models: Dict[str, Any]
    inference_time_ms: float


@router.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Perform inference on a single log
    
    Args:
        request: Prediction request with log data
        
    Returns:
        Prediction results
    """
    if _inference_service is None or not _inference_service.models_loaded:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    try:
        # Preprocess
        features = _inference_service.preprocess_log(request.log_data)
        if features is None:
            raise HTTPException(status_code=400, detail="Failed to preprocess log data")
        
        # Predict
        results = _inference_service.predict(features)
        if results is None:
            raise HTTPException(status_code=500, detail="Prediction failed")
        
        # Add log_id
        results['log_id'] = request.log_id
        
        # Store results
        _inference_service._store_results(request.log_id, results)
        
        return results
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@router.get("/predict/{log_id}")
async def get_prediction(log_id: str):
    """
    Get prediction results for a specific log
    
    Args:
        log_id: Log identifier
        
    Returns:
        Prediction results from database
    """
    if _inference_service is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        query = """
            SELECT * FROM inference_results
            WHERE log_id = ?
            LIMIT 1
        """
        
        result = _inference_service.cassandra.session.execute(query, (log_id,)).one()
        
        if result is None:
            raise HTTPException(status_code=404, detail=f"No results found for log {log_id}")
        
        import json
        return {
            "log_id": result.log_id,
            "timestamp": result.timestamp.isoformat(),
            "predicted_class": result.predicted_class,
            "confidence": result.confidence,
            "is_anomaly": result.is_anomaly,
            "anomaly_confidence": result.anomaly_confidence,
            "inference_time_ms": result.inference_time_ms,
            "results": json.loads(result.results_json) if result.results_json else {}
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")
