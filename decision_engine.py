"""
Decision Engine - Merges model results and generates structured reports
"""
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime
from enum import Enum

logger = logging.getLogger(__name__)


class FlightState(str, Enum):
    """Flight state classifications"""
    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"
    CRASH = "crash"
    UNKNOWN = "unknown"


class FaultCause(str, Enum):
    """Possible fault causes"""
    NONE = "none"
    GPS_LOSS = "gps_loss"
    MOTOR_FAILURE = "motor_failure"
    BATTERY_CRITICAL = "battery_critical"
    SENSOR_MALFUNCTION = "sensor_malfunction"
    COMMUNICATION_LOSS = "communication_loss"
    ENVIRONMENTAL = "environmental"
    CONTROL_INSTABILITY = "control_instability"
    MECHANICAL_FAILURE = "mechanical_failure"
    UNKNOWN = "unknown"


class DecisionEngine:
    """
    Decision Engine that merges model results and generates structured reports
    """
    
    def __init__(self):
        # Thresholds for decision making
        self.anomaly_threshold_high = 0.8
        self.anomaly_threshold_medium = 0.5
        self.confidence_threshold = 0.7
        
        # Fault cause mapping based on features
        self.fault_indicators = {
            FaultCause.GPS_LOSS: ['gps_loss_events', 'gps_satellites_min', 'gps_fix_type_mode'],
            FaultCause.MOTOR_FAILURE: ['motor_.*_std', 'max_vibration', 'sensor_clipping_count'],
            FaultCause.BATTERY_CRITICAL: ['battery_min_voltage', 'battery_min_remaining', 'battery_voltage_drop'],
            FaultCause.SENSOR_MALFUNCTION: ['sensor_clipping_count', 'mag_deviation', 'innovation_test_.*_max'],
            FaultCause.COMMUNICATION_LOSS: ['rc_rssi_min', 'rc_signal_loss_count'],
            FaultCause.ENVIRONMENTAL: ['max_wind_speed_ms', 'pressure_change_pa', 'max_temperature_c'],
            FaultCause.CONTROL_INSTABILITY: ['max_roll_deg', 'max_pitch_deg', 'jerk_.*_max'],
            FaultCause.MECHANICAL_FAILURE: ['max_vibration', 'sudden_landing_events', 'max_vertical_accel']
        }
    
    def merge_results(
        self,
        model_results: Dict[str, Any],
        features: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Merge results from multiple models and generate final decision
        
        Args:
            model_results: Results from all models
            features: Original features (optional, for fault diagnosis)
            
        Returns:
            Merged decision report
        """
        try:
            # Extract model predictions
            ensemble = model_results.get('ensemble', {})
            models = model_results.get('models', {})
            
            # Determine flight state
            flight_state = self._determine_flight_state(ensemble, models)
            
            # Determine fault cause
            fault_cause = self._determine_fault_cause(ensemble, models, features)
            
            # Calculate overall confidence
            confidence = self._calculate_confidence(ensemble, models)
            
            # Generate recommendations
            recommendations = self._generate_recommendations(flight_state, fault_cause, ensemble)
            
            # Resolve conflicts between models
            conflicts = self._detect_conflicts(models)
            
            # Build structured report
            report = {
                'timestamp': datetime.utcnow().isoformat() + 'Z',
                'decision': {
                    'state': flight_state.value,
                    'cause': fault_cause.value,
                    'confidence': confidence,
                    'severity': self._calculate_severity(flight_state, ensemble)
                },
                'model_consensus': {
                    'classification_agreement': self._check_classification_agreement(models),
                    'anomaly_agreement': self._check_anomaly_agreement(models),
                    'conflicts': conflicts
                },
                'anomaly_analysis': {
                    'is_anomaly': ensemble.get('is_anomaly', False),
                    'anomaly_score': ensemble.get('anomaly_confidence', 0.0),
                    'anomaly_level': self._categorize_anomaly_level(ensemble.get('anomaly_confidence', 0.0))
                },
                'classification': {
                    'predicted_class': ensemble.get('final_class', 'unknown'),
                    'confidence': ensemble.get('confidence', 0.0),
                    'alternative_classes': self._get_alternative_classes(models)
                },
                'fault_diagnosis': {
                    'primary_cause': fault_cause.value,
                    'contributing_factors': self._identify_contributing_factors(features) if features else [],
                    'indicators': self._get_fault_indicators(fault_cause, features) if features else {}
                },
                'recommendations': recommendations,
                'model_details': self._format_model_details(models)
            }
            
            return report
            
        except Exception as e:
            logger.error(f"Error in decision engine: {e}", exc_info=True)
            return self._create_fallback_report()
    
    def _determine_flight_state(
        self,
        ensemble: Dict[str, Any],
        models: Dict[str, Any]
    ) -> FlightState:
        """Determine overall flight state"""
        
        # Check if anomaly detected
        is_anomaly = ensemble.get('is_anomaly', False)
        anomaly_score = ensemble.get('anomaly_confidence', 0.0)
        predicted_class = ensemble.get('final_class', 'unknown')
        
        # Critical conditions
        if anomaly_score > self.anomaly_threshold_high:
            if 'crash' in predicted_class.lower() or 'critical' in predicted_class.lower():
                return FlightState.CRASH
            return FlightState.CRITICAL
        
        # Warning conditions
        if anomaly_score > self.anomaly_threshold_medium or is_anomaly:
            return FlightState.WARNING
        
        # Check classification
        if predicted_class.lower() in ['crash', 'critical', 'failure']:
            return FlightState.CRITICAL
        elif predicted_class.lower() in ['warning', 'anomaly', 'degraded']:
            return FlightState.WARNING
        elif predicted_class.lower() in ['normal', 'nominal', 'healthy']:
            return FlightState.NORMAL
        
        return FlightState.UNKNOWN
    
    def _determine_fault_cause(
        self,
        ensemble: Dict[str, Any],
        models: Dict[str, Any],
        features: Dict[str, Any] = None
    ) -> FaultCause:
        """Determine most likely fault cause"""
        
        if not ensemble.get('is_anomaly', False):
            return FaultCause.NONE
        
        if not features:
            return FaultCause.UNKNOWN
        
        # Score each potential cause
        cause_scores = {}
        
        for cause, indicators in self.fault_indicators.items():
            score = 0
            for indicator in indicators:
                # Check if indicator exists in features
                if indicator in features:
                    value = features[indicator]
                    # Simple scoring based on value ranges
                    if 'gps' in indicator and value < 8:
                        score += 2
                    elif 'battery' in indicator and value < 14:
                        score += 2
                    elif 'vibration' in indicator and value > 15:
                        score += 2
                    elif 'rssi' in indicator and value < 50:
                        score += 2
                    elif 'wind' in indicator and value > 10:
                        score += 1
                    elif 'jerk' in indicator and value > 5:
                        score += 1
            
            if score > 0:
                cause_scores[cause] = score
        
        # Return cause with highest score
        if cause_scores:
            return max(cause_scores, key=cause_scores.get)
        
        return FaultCause.UNKNOWN
    
    def _calculate_confidence(
        self,
        ensemble: Dict[str, Any],
        models: Dict[str, Any]
    ) -> float:
        """Calculate overall confidence in the decision"""
        
        confidences = []
        
        # Ensemble confidence
        if 'confidence' in ensemble:
            confidences.append(ensemble['confidence'])
        
        # Model confidences
        for model_name, model_result in models.items():
            if 'confidence' in model_result:
                confidences.append(model_result['confidence'])
        
        if not confidences:
            return 0.0
        
        # Weighted average (ensemble gets more weight)
        if len(confidences) > 1:
            return (confidences[0] * 2 + sum(confidences[1:])) / (len(confidences) + 1)
        
        return confidences[0]
    
    def _calculate_severity(
        self,
        flight_state: FlightState,
        ensemble: Dict[str, Any]
    ) -> int:
        """Calculate severity score (0-10)"""
        
        base_severity = {
            FlightState.NORMAL: 0,
            FlightState.WARNING: 4,
            FlightState.CRITICAL: 7,
            FlightState.CRASH: 10,
            FlightState.UNKNOWN: 2
        }
        
        severity = base_severity.get(flight_state, 0)
        
        # Adjust based on anomaly score
        anomaly_score = ensemble.get('anomaly_confidence', 0.0)
        severity += int(anomaly_score * 3)
        
        return min(severity, 10)
    
    def _check_classification_agreement(self, models: Dict[str, Any]) -> float:
        """Check agreement between classification models"""
        
        classifications = []
        for model_name in ['reptile', 'random_forest']:
            if model_name in models and 'predicted_class' in models[model_name]:
                classifications.append(models[model_name]['predicted_class'])
        
        if len(classifications) < 2:
            return 1.0
        
        # Check if all agree
        if len(set(classifications)) == 1:
            return 1.0
        
        return 0.5  # Partial agreement
    
    def _check_anomaly_agreement(self, models: Dict[str, Any]) -> float:
        """Check agreement between anomaly detection models"""
        
        anomalies = []
        for model_name in ['autoencoder', 'isolation_forest']:
            if model_name in models and 'is_anomaly' in models[model_name]:
                anomalies.append(models[model_name]['is_anomaly'])
        
        if len(anomalies) < 2:
            return 1.0
        
        # Check if all agree
        if len(set(anomalies)) == 1:
            return 1.0
        
        return 0.5  # Partial agreement
    
    def _detect_conflicts(self, models: Dict[str, Any]) -> List[str]:
        """Detect conflicts between model predictions"""
        
        conflicts = []
        
        # Check classification conflicts
        classifications = {}
        for model_name in ['reptile', 'random_forest']:
            if model_name in models and 'predicted_class' in models[model_name]:
                classifications[model_name] = models[model_name]['predicted_class']
        
        if len(set(classifications.values())) > 1:
            conflicts.append(f"Classification conflict: {classifications}")
        
        # Check anomaly conflicts
        anomalies = {}
        for model_name in ['autoencoder', 'isolation_forest']:
            if model_name in models and 'is_anomaly' in models[model_name]:
                anomalies[model_name] = models[model_name]['is_anomaly']
        
        if len(set(anomalies.values())) > 1:
            conflicts.append(f"Anomaly detection conflict: {anomalies}")
        
        return conflicts
    
    def _categorize_anomaly_level(self, anomaly_score: float) -> str:
        """Categorize anomaly level"""
        
        if anomaly_score < 0.3:
            return "none"
        elif anomaly_score < 0.5:
            return "low"
        elif anomaly_score < 0.7:
            return "medium"
        elif anomaly_score < 0.9:
            return "high"
        else:
            return "critical"
    
    def _get_alternative_classes(self, models: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Get alternative class predictions"""
        
        alternatives = []
        
        for model_name, model_result in models.items():
            if 'probabilities' in model_result:
                probs = model_result['probabilities']
                # Sort by probability
                sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
                # Get top 3 alternatives (excluding the top prediction)
                for class_name, prob in sorted_probs[1:4]:
                    alternatives.append({
                        'class': class_name,
                        'probability': prob,
                        'model': model_name
                    })
        
        # Sort by probability and return top 3
        alternatives.sort(key=lambda x: x['probability'], reverse=True)
        return alternatives[:3]
    
    def _identify_contributing_factors(self, features: Dict[str, Any]) -> List[str]:
        """Identify contributing factors to the issue"""
        
        factors = []
        
        if not features:
            return factors
        
        # Check various indicators
        if features.get('battery_min_voltage', 20) < 14:
            factors.append("Low battery voltage")
        
        if features.get('gps_satellites_min', 12) < 8:
            factors.append("Insufficient GPS satellites")
        
        if features.get('max_vibration', 0) > 15:
            factors.append("High vibration levels")
        
        if features.get('max_wind_speed_ms', 0) > 10:
            factors.append("Strong wind conditions")
        
        if features.get('rc_rssi_min', 100) < 50:
            factors.append("Weak RC signal")
        
        if features.get('sensor_clipping_count', 0) > 0:
            factors.append("Sensor clipping detected")
        
        if features.get('failsafe_triggered', False):
            factors.append("Failsafe triggered")
        
        return factors
    
    def _get_fault_indicators(
        self,
        fault_cause: FaultCause,
        features: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Get specific indicators for the identified fault"""
        
        indicators = {}
        
        if fault_cause == FaultCause.GPS_LOSS:
            indicators['satellites'] = features.get('gps_satellites_min', 0)
            indicators['fix_type'] = features.get('gps_fix_type_mode', 0)
            indicators['loss_events'] = features.get('gps_loss_events', 0)
        
        elif fault_cause == FaultCause.MOTOR_FAILURE:
            indicators['vibration'] = features.get('max_vibration', 0)
            indicators['clipping'] = features.get('sensor_clipping_count', 0)
        
        elif fault_cause == FaultCause.BATTERY_CRITICAL:
            indicators['min_voltage'] = features.get('battery_min_voltage', 0)
            indicators['remaining'] = features.get('battery_min_remaining', 0)
            indicators['voltage_drop'] = features.get('battery_voltage_drop', 0)
        
        elif fault_cause == FaultCause.COMMUNICATION_LOSS:
            indicators['rssi'] = features.get('rc_rssi_min', 0)
            indicators['signal_loss_count'] = features.get('rc_signal_loss_count', 0)
        
        elif fault_cause == FaultCause.ENVIRONMENTAL:
            indicators['wind_speed'] = features.get('max_wind_speed_ms', 0)
            indicators['pressure_change'] = features.get('pressure_change_pa', 0)
            indicators['temperature'] = features.get('max_temperature_c', 0)
        
        return indicators
    
    def _generate_recommendations(
        self,
        flight_state: FlightState,
        fault_cause: FaultCause,
        ensemble: Dict[str, Any]
    ) -> List[str]:
        """Generate actionable recommendations"""
        
        recommendations = []
        
        if flight_state == FlightState.CRASH:
            recommendations.append("IMMEDIATE: Ground all similar drones for inspection")
            recommendations.append("Retrieve and analyze flight logs in detail")
            recommendations.append("Inspect hardware for damage")
        
        elif flight_state == FlightState.CRITICAL:
            recommendations.append("Land drone immediately if still airborne")
            recommendations.append("Perform thorough pre-flight inspection before next flight")
            recommendations.append("Review and address identified fault causes")
        
        elif flight_state == FlightState.WARNING:
            recommendations.append("Monitor drone closely during flight")
            recommendations.append("Consider landing if conditions worsen")
            recommendations.append("Schedule maintenance check")
        
        # Fault-specific recommendations
        if fault_cause == FaultCause.GPS_LOSS:
            recommendations.append("Check GPS antenna and connections")
            recommendations.append("Verify GPS module firmware is up to date")
            recommendations.append("Avoid flying in areas with poor GPS coverage")
        
        elif fault_cause == FaultCause.MOTOR_FAILURE:
            recommendations.append("Inspect motors and propellers for damage")
            recommendations.append("Check motor bearings and ESC connections")
            recommendations.append("Verify motor calibration")
        
        elif fault_cause == FaultCause.BATTERY_CRITICAL:
            recommendations.append("Replace or recharge battery immediately")
            recommendations.append("Check battery health and cell balance")
            recommendations.append("Review battery voltage cutoff settings")
        
        elif fault_cause == FaultCause.COMMUNICATION_LOSS:
            recommendations.append("Check RC transmitter and receiver")
            recommendations.append("Verify antenna orientation and condition")
            recommendations.append("Test in area with less interference")
        
        elif fault_cause == FaultCause.ENVIRONMENTAL:
            recommendations.append("Avoid flying in adverse weather conditions")
            recommendations.append("Check weather forecast before flight")
            recommendations.append("Consider wind speed and direction")
        
        return recommendations
    
    def _format_model_details(self, models: Dict[str, Any]) -> Dict[str, Any]:
        """Format model details for the report"""
        
        details = {}
        
        for model_name, model_result in models.items():
            details[model_name] = {
                'prediction': model_result.get('predicted_class') or model_result.get('is_anomaly'),
                'confidence': model_result.get('confidence') or model_result.get('anomaly_score'),
                'details': {k: v for k, v in model_result.items() 
                           if k not in ['predicted_class', 'confidence', 'is_anomaly', 'anomaly_score']}
            }
        
        return details
    
    def _create_fallback_report(self) -> Dict[str, Any]:
        """Create a fallback report when decision engine fails"""
        
        return {
            'timestamp': datetime.utcnow().isoformat() + 'Z',
            'decision': {
                'state': FlightState.UNKNOWN.value,
                'cause': FaultCause.UNKNOWN.value,
                'confidence': 0.0,
                'severity': 0
            },
            'error': 'Decision engine failed to process results',
            'recommendations': ['Manual review required']
        }
