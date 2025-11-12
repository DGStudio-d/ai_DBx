"""
Metrics collection for Inference Service
"""
from prometheus_client import Counter, Histogram, Gauge
import time


class InferenceMetrics:
    """Prometheus metrics for inference service"""
    
    def __init__(self):
        # Counters
        self.inferences_total = Counter(
            'inference_total',
            'Total number of inferences performed'
        )
        
        self.inferences_success = Counter(
            'inference_success_total',
            'Total number of successful inferences'
        )
        
        self.inferences_error = Counter(
            'inference_error_total',
            'Total number of failed inferences'
        )
        
        self.preprocessing_errors = Counter(
            'preprocessing_error_total',
            'Total number of preprocessing errors'
        )
        
        # Histograms
        self.inference_duration = Histogram(
            'inference_duration_seconds',
            'Time spent performing inference',
            buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]
        )
        
        self.preprocessing_duration = Histogram(
            'preprocessing_duration_seconds',
            'Time spent preprocessing data',
            buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
        )
        
        # Gauges
        self.models_loaded = Gauge(
            'models_loaded',
            'Number of models currently loaded'
        )
        
        self.active_inferences = Gauge(
            'active_inferences',
            'Number of inferences currently in progress'
        )
    
    def record_inference(self, duration: float):
        """Record a successful inference"""
        self.inferences_total.inc()
        self.inferences_success.inc()
        self.inference_duration.observe(duration)
    
    def record_error(self):
        """Record an inference error"""
        self.inferences_total.inc()
        self.inferences_error.inc()
    
    def record_preprocessing(self, duration: float):
        """Record preprocessing time"""
        self.preprocessing_duration.observe(duration)
    
    def record_preprocessing_error(self):
        """Record a preprocessing error"""
        self.preprocessing_errors.inc()
    
    def set_models_loaded(self, count: int):
        """Set number of loaded models"""
        self.models_loaded.set(count)
    
    def get_metrics(self) -> dict:
        """Get current metrics as dictionary"""
        return {
            'inferences_total': self.inferences_total._value.get(),
            'inferences_success': self.inferences_success._value.get(),
            'inferences_error': self.inferences_error._value.get(),
            'preprocessing_errors': self.preprocessing_errors._value.get()
        }
