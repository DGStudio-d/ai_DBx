"""
Analysis endpoints with decision engine integration
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, Optional, List

router = APIRouter(tags=["analyze"])

# Global reference to inference service
_inference_service = None


def set_inference_service(service):
    """Set the global inference service reference"""
    global _inference_service
    _inference_service = service


class AnalyzeLogRequest(BaseModel):
    """Request model for log analysis"""
    log_id: str
    log_data: Dict[str, Any]
    source: Optional[str] = "api"
    include_raw_features: Optional[bool] = False


class DecisionReport(BaseModel):
    """Decision report model"""
    timestamp: str
    decision: Dict[str, Any]
    model_consensus: Dict[str, Any]
    anomaly_analysis: Dict[str, Any]
    classification: Dict[str, Any]
    fault_diagnosis: Dict[str, Any]
    recommendations: List[str]
    model_details: Dict[str, Any]


class AnalyzeLogResponse(BaseModel):
    """Response model for log analysis"""
    log_id: str
    timestamp: str
    decision_report: DecisionReport
    inference_time_ms: float
    raw_predictions: Optional[Dict[str, Any]] = None


@router.post("/analyze_log", response_model=AnalyzeLogResponse)
async def analyze_log(request: AnalyzeLogRequest):
    """
    Analyze a flight log and generate comprehensive report
    
    This endpoint:
    1. Preprocesses the log data
    2. Runs all ML models
    3. Merges results with decision engine
    4. Generates structured report with recommendations
    
    Args:
        request: Analysis request with log data
        
    Returns:
        Comprehensive analysis report with decision, fault diagnosis, and recommendations
    """
    if _inference_service is None or not _inference_service.models_loaded:
        raise HTTPException(status_code=503, detail="Service not ready")
    
    try:
        # Preprocess
        features = _inference_service.preprocess_log(request.log_data)
        if features is None:
            raise HTTPException(
                status_code=400,
                detail="Failed to preprocess log data. Check data quality and required fields."
            )
        
        # Predict
        results = _inference_service.predict(features)
        if results is None:
            raise HTTPException(status_code=500, detail="Prediction failed")
        
        # Build response
        response = {
            "log_id": request.log_id,
            "timestamp": results['timestamp'],
            "decision_report": results['decision_report'],
            "inference_time_ms": results['inference_time_ms']
        }
        
        # Include raw predictions if requested
        if request.include_raw_features:
            response['raw_predictions'] = {
                'ensemble': results['ensemble'],
                'models': results['models']
            }
        
        # Store results
        _inference_service._store_results(request.log_id, results)
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis error: {str(e)}")


@router.get("/get_anomaly_report/{log_id}")
async def get_anomaly_report(log_id: str):
    """
    Get anomaly detection report for a specific log
    
    Args:
        log_id: Log identifier
        
    Returns:
        Anomaly detection details from autoencoder and isolation forest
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
        full_results = json.loads(result.results_json) if result.results_json else {}
        
        # Extract anomaly-specific information
        anomaly_report = {
            "log_id": log_id,
            "timestamp": result.timestamp.isoformat(),
            "is_anomaly": result.is_anomaly,
            "anomaly_confidence": result.anomaly_confidence,
            "anomaly_analysis": full_results.get('decision_report', {}).get('anomaly_analysis', {}),
            "models": {
                "autoencoder": full_results.get('models', {}).get('autoencoder', {}),
                "isolation_forest": full_results.get('models', {}).get('isolation_forest', {})
            },
            "fault_diagnosis": full_results.get('decision_report', {}).get('fault_diagnosis', {}),
            "recommendations": full_results.get('decision_report', {}).get('recommendations', [])
        }
        
        return anomaly_report
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")


@router.get("/get_classification_report/{log_id}")
async def get_classification_report(log_id: str):
    """
    Get classification report for a specific log
    
    Args:
        log_id: Log identifier
        
    Returns:
        Classification details from Reptile and Random Forest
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
        full_results = json.loads(result.results_json) if result.results_json else {}
        
        # Extract classification-specific information
        classification_report = {
            "log_id": log_id,
            "timestamp": result.timestamp.isoformat(),
            "predicted_class": result.predicted_class,
            "confidence": result.confidence,
            "classification": full_results.get('decision_report', {}).get('classification', {}),
            "models": {
                "reptile": full_results.get('models', {}).get('reptile', {}),
                "random_forest": full_results.get('models', {}).get('random_forest', {})
            },
            "model_consensus": full_results.get('decision_report', {}).get('model_consensus', {}),
            "decision": full_results.get('decision_report', {}).get('decision', {})
        }
        
        return classification_report
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")


@router.get("/get_full_report/{log_id}")
async def get_full_report(log_id: str):
    """
    Get complete analysis report for a specific log
    
    Args:
        log_id: Log identifier
        
    Returns:
        Complete analysis report with all details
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
        full_results = json.loads(result.results_json) if result.results_json else {}
        
        return {
            "log_id": log_id,
            "timestamp": result.timestamp.isoformat(),
            "decision_report": full_results.get('decision_report', {}),
            "ensemble": full_results.get('ensemble', {}),
            "models": full_results.get('models', {}),
            "inference_time_ms": result.inference_time_ms
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")


@router.post("/compare_logs")
async def compare_logs(log_ids: List[str]):
    """
    Compare multiple logs side by side
    
    Args:
        log_ids: List of log identifiers to compare
        
    Returns:
        Comparison of logs with key differences highlighted
    """
    if _inference_service is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    if len(log_ids) < 2:
        raise HTTPException(status_code=400, detail="At least 2 log IDs required for comparison")
    
    if len(log_ids) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 logs can be compared at once")
    
    try:
        query = """
            SELECT * FROM inference_results
            WHERE log_id = ?
            LIMIT 1
        """
        
        logs = []
        for log_id in log_ids:
            result = _inference_service.cassandra.session.execute(query, (log_id,)).one()
            if result:
                import json
                full_results = json.loads(result.results_json) if result.results_json else {}
                logs.append({
                    "log_id": log_id,
                    "timestamp": result.timestamp.isoformat(),
                    "state": full_results.get('decision_report', {}).get('decision', {}).get('state'),
                    "cause": full_results.get('decision_report', {}).get('decision', {}).get('cause'),
                    "severity": full_results.get('decision_report', {}).get('decision', {}).get('severity'),
                    "is_anomaly": result.is_anomaly,
                    "anomaly_confidence": result.anomaly_confidence,
                    "predicted_class": result.predicted_class,
                    "confidence": result.confidence
                })
        
        if len(logs) < 2:
            raise HTTPException(status_code=404, detail="Not enough logs found for comparison")
        
        # Identify differences
        states = set(log['state'] for log in logs)
        causes = set(log['cause'] for log in logs)
        
        comparison = {
            "logs": logs,
            "summary": {
                "total_logs": len(logs),
                "unique_states": len(states),
                "unique_causes": len(causes),
                "anomaly_count": sum(1 for log in logs if log['is_anomaly']),
                "avg_severity": sum(log['severity'] for log in logs) / len(logs),
                "avg_confidence": sum(log['confidence'] for log in logs) / len(logs)
            },
            "differences": {
                "states": list(states),
                "causes": list(causes)
            }
        }
        
        return comparison
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Comparison error: {str(e)}")
