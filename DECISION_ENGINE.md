# Decision Engine Documentation

## Overview

The Decision Engine is an intelligent layer that merges predictions from multiple ML models, resolves conflicts, diagnoses faults, and generates actionable recommendations.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Decision Engine                          │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Model Results ──→ Conflict Resolution ──→ State Decision   │
│                                                              │
│  Features ──────→ Fault Diagnosis ──────→ Cause Detection   │
│                                                              │
│  State + Cause ─→ Recommendation Engine ─→ Action Items     │
│                                                              │
│  All Inputs ────→ Confidence Calculation ─→ Final Report    │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

## Flight States

The engine classifies flights into 5 states:

| State | Description | Severity | Action Required |
|-------|-------------|----------|-----------------|
| **NORMAL** | Flight operating within normal parameters | 0-2 | None |
| **WARNING** | Minor anomalies detected | 3-5 | Monitor closely |
| **CRITICAL** | Serious issues detected | 6-8 | Land immediately |
| **CRASH** | Crash detected or imminent | 9-10 | Emergency response |
| **UNKNOWN** | Unable to determine state | 1-3 | Manual review |

## Fault Causes

The engine can identify 9 types of faults:

### 1. GPS Loss
**Indicators:**
- Low satellite count (< 8)
- Poor fix type
- GPS loss events

**Recommendations:**
- Check GPS antenna
- Update GPS firmware
- Avoid areas with poor coverage

### 2. Motor Failure
**Indicators:**
- High vibration (> 15 m/s²)
- Motor output variance
- Sensor clipping

**Recommendations:**
- Inspect motors and propellers
- Check ESC connections
- Verify motor calibration

### 3. Battery Critical
**Indicators:**
- Low voltage (< 14V)
- Low remaining capacity
- High voltage drop

**Recommendations:**
- Replace/recharge battery
- Check cell balance
- Review voltage cutoff settings

### 4. Sensor Malfunction
**Indicators:**
- Sensor clipping
- Magnetic field deviation
- Innovation test failures

**Recommendations:**
- Calibrate sensors
- Check sensor connections
- Update firmware

### 5. Communication Loss
**Indicators:**
- Low RSSI (< 50)
- Signal loss events
- RC link quality degradation

**Recommendations:**
- Check transmitter/receiver
- Verify antenna condition
- Reduce interference

### 6. Environmental
**Indicators:**
- High wind speed (> 10 m/s)
- Pressure changes
- Temperature extremes

**Recommendations:**
- Avoid adverse weather
- Check forecast
- Consider wind direction

### 7. Control Instability
**Indicators:**
- Excessive roll/pitch angles
- High jerk values
- Attitude oscillations

**Recommendations:**
- Review PID tuning
- Check control gains
- Verify sensor calibration

### 8. Mechanical Failure
**Indicators:**
- High vibration
- Sudden landing events
- Vertical acceleration spikes

**Recommendations:**
- Inspect airframe
- Check mounting hardware
- Look for structural damage

## API Endpoints

### 1. Analyze Log
**Endpoint:** `POST /analyze_log`

Comprehensive analysis with decision engine.

**Request:**
```json
{
  "log_id": "flight_001",
  "log_data": { ... },
  "include_raw_features": false
}
```

**Response:**
```json
{
  "log_id": "flight_001",
  "timestamp": "2024-11-12T10:30:00Z",
  "decision_report": {
    "timestamp": "2024-11-12T10:30:00Z",
    "decision": {
      "state": "warning",
      "cause": "battery_critical",
      "confidence": 0.87,
      "severity": 5
    },
    "model_consensus": {
      "classification_agreement": 1.0,
      "anomaly_agreement": 0.5,
      "conflicts": []
    },
    "anomaly_analysis": {
      "is_anomaly": true,
      "anomaly_score": 0.65,
      "anomaly_level": "medium"
    },
    "classification": {
      "predicted_class": "degraded",
      "confidence": 0.89,
      "alternative_classes": [...]
    },
    "fault_diagnosis": {
      "primary_cause": "battery_critical",
      "contributing_factors": [
        "Low battery voltage",
        "High vibration levels"
      ],
      "indicators": {
        "min_voltage": 13.2,
        "remaining": 0.15,
        "voltage_drop": 2.3
      }
    },
    "recommendations": [
      "Land drone immediately if still airborne",
      "Replace or recharge battery immediately",
      "Check battery health and cell balance"
    ],
    "model_details": { ... }
  },
  "inference_time_ms": 23.5
}
```

### 2. Get Anomaly Report
**Endpoint:** `GET /get_anomaly_report/{log_id}`

Retrieve anomaly-specific analysis.

**Response:**
```json
{
  "log_id": "flight_001",
  "timestamp": "2024-11-12T10:30:00Z",
  "is_anomaly": true,
  "anomaly_confidence": 0.65,
  "anomaly_analysis": {
    "is_anomaly": true,
    "anomaly_score": 0.65,
    "anomaly_level": "medium"
  },
  "models": {
    "autoencoder": {
      "is_anomaly": true,
      "reconstruction_error": 0.0234,
      "anomaly_score": 0.68
    },
    "isolation_forest": {
      "is_anomaly": false,
      "anomaly_score": 0.42
    }
  },
  "fault_diagnosis": { ... },
  "recommendations": [ ... ]
}
```

### 3. Get Classification Report
**Endpoint:** `GET /get_classification_report/{log_id}`

Retrieve classification-specific analysis.

**Response:**
```json
{
  "log_id": "flight_001",
  "timestamp": "2024-11-12T10:30:00Z",
  "predicted_class": "degraded",
  "confidence": 0.89,
  "classification": {
    "predicted_class": "degraded",
    "confidence": 0.89,
    "alternative_classes": [
      {"class": "normal", "probability": 0.08},
      {"class": "critical", "probability": 0.03}
    ]
  },
  "models": {
    "reptile": {
      "predicted_class": "degraded",
      "confidence": 0.91
    },
    "random_forest": {
      "predicted_class": "degraded",
      "confidence": 0.87
    }
  },
  "model_consensus": {
    "classification_agreement": 1.0,
    "anomaly_agreement": 0.5,
    "conflicts": []
  },
  "decision": {
    "state": "warning",
    "cause": "battery_critical",
    "confidence": 0.87,
    "severity": 5
  }
}
```

### 4. Get Full Report
**Endpoint:** `GET /get_full_report/{log_id}`

Retrieve complete analysis report.

### 5. Compare Logs
**Endpoint:** `POST /compare_logs`

Compare multiple logs side by side.

**Request:**
```json
["flight_001", "flight_002", "flight_003"]
```

**Response:**
```json
{
  "logs": [
    {
      "log_id": "flight_001",
      "state": "warning",
      "cause": "battery_critical",
      "severity": 5,
      "is_anomaly": true,
      "anomaly_confidence": 0.65
    },
    ...
  ],
  "summary": {
    "total_logs": 3,
    "unique_states": 2,
    "unique_causes": 2,
    "anomaly_count": 2,
    "avg_severity": 4.3,
    "avg_confidence": 0.82
  },
  "differences": {
    "states": ["normal", "warning"],
    "causes": ["none", "battery_critical"]
  }
}
```

## Decision Logic

### State Determination

```python
if anomaly_score > 0.8:
    if "crash" in predicted_class:
        return CRASH
    return CRITICAL

if anomaly_score > 0.5 or is_anomaly:
    return WARNING

if predicted_class in ["normal", "nominal", "healthy"]:
    return NORMAL

return UNKNOWN
```

### Fault Cause Detection

The engine scores each potential cause based on feature values:

```python
cause_scores = {}

for cause, indicators in fault_indicators.items():
    score = 0
    for indicator in indicators:
        if indicator_value_is_abnormal:
            score += weight
    
    cause_scores[cause] = score

return cause_with_highest_score
```

### Confidence Calculation

Weighted average of model confidences:

```python
confidence = (ensemble_confidence * 2 + sum(model_confidences)) / (num_models + 1)
```

### Severity Calculation

Base severity from state + anomaly score adjustment:

```python
severity = base_severity[state] + int(anomaly_score * 3)
severity = min(severity, 10)
```

## Conflict Resolution

The engine detects and reports conflicts between models:

### Classification Conflicts
When Reptile and Random Forest predict different classes.

### Anomaly Conflicts
When Autoencoder and Isolation Forest disagree on anomaly status.

### Resolution Strategy
- Use ensemble voting for final decision
- Report conflicts in decision report
- Include alternative predictions
- Calculate agreement scores

## Recommendation Engine

Generates actionable recommendations based on:

1. **Flight State**: Immediate actions required
2. **Fault Cause**: Specific troubleshooting steps
3. **Severity**: Urgency of actions
4. **Contributing Factors**: Additional considerations

### Recommendation Priority

1. **IMMEDIATE**: Safety-critical actions
2. **HIGH**: Actions to prevent further issues
3. **MEDIUM**: Maintenance and inspection
4. **LOW**: Preventive measures

## Usage Examples

### Example 1: Normal Flight

```bash
curl -X POST http://localhost:8006/analyze_log \
  -H "Content-Type: application/json" \
  -d '{
    "log_id": "flight_001",
    "log_data": { ... }
  }'
```

**Result:**
- State: NORMAL
- Cause: NONE
- Severity: 0
- Recommendations: None

### Example 2: Battery Warning

```bash
curl -X POST http://localhost:8006/analyze_log \
  -H "Content-Type: application/json" \
  -d '{
    "log_id": "flight_002",
    "log_data": {
      "battery_status": {
        "voltage_v": [13.5, 13.2, 13.0],
        "remaining": [0.2, 0.15, 0.1]
      },
      ...
    }
  }'
```

**Result:**
- State: WARNING
- Cause: BATTERY_CRITICAL
- Severity: 5
- Recommendations:
  - Monitor battery closely
  - Land if voltage drops further
  - Replace battery after flight

### Example 3: GPS Loss

```bash
curl -X POST http://localhost:8006/analyze_log \
  -H "Content-Type: application/json" \
  -d '{
    "log_id": "flight_003",
    "log_data": {
      "sensor_gps": {
        "satellites_used": [5, 4, 3, 2],
        "fix_type": [2, 2, 1, 0]
      },
      ...
    }
  }'
```

**Result:**
- State: CRITICAL
- Cause: GPS_LOSS
- Severity: 7
- Recommendations:
  - Land immediately
  - Check GPS antenna
  - Avoid flying in this area

## Integration

### With Existing Services

The Decision Engine integrates seamlessly:

```
Data Processor → AI Analysis → Inference Service → Decision Engine
                                                          ↓
                                                    Structured Report
                                                          ↓
                                                    Kafka + Cassandra
```

### With Monitoring

Decision reports are stored in Cassandra and can be:
- Queried via API
- Visualized in Grafana
- Used for alerting
- Analyzed for trends

### With Alerting

Configure alerts based on:
- Flight state (CRITICAL, CRASH)
- Severity level (> 7)
- Specific fault causes
- Anomaly confidence (> 0.8)

## Performance

- **Decision Time**: 1-5ms
- **Total Latency**: 20-75ms (including inference)
- **Throughput**: 15-65 logs/second

## Testing

```bash
# Run decision engine tests
python inference-service/test_decision_engine.py

# Test specific endpoint
curl http://localhost:8006/analyze_log -d @test_log.json
```

## Configuration

Adjust thresholds in `decision_engine.py`:

```python
self.anomaly_threshold_high = 0.8
self.anomaly_threshold_medium = 0.5
self.confidence_threshold = 0.7
```

## Best Practices

1. **Always review recommendations** before taking action
2. **Consider context** - decision engine doesn't know everything
3. **Use comparison** to identify patterns across flights
4. **Monitor confidence** - low confidence may need manual review
5. **Check for conflicts** - investigate when models disagree

## Troubleshooting

### Low Confidence
- Check data quality
- Verify all sensors present
- Review feature extraction

### Incorrect Fault Cause
- Adjust fault indicators
- Add more training data
- Fine-tune thresholds

### Conflicts Between Models
- Normal for edge cases
- Review alternative predictions
- Consider ensemble confidence

## Future Enhancements

- [ ] Machine learning for recommendation generation
- [ ] Historical pattern analysis
- [ ] Predictive maintenance scheduling
- [ ] Multi-flight correlation
- [ ] Automated root cause analysis
- [ ] Integration with maintenance systems

## Support

For issues or questions:
- Check logs: `docker-compose logs inference-service`
- Test endpoint: `python test_decision_engine.py`
- Review documentation: README.md, DEPLOYMENT.md
