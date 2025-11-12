# Inference Service

Real-time drone log inference service using trained ML models with comprehensive preprocessing.

## Overview

The Inference Service consumes raw drone logs from Kafka, applies the same preprocessing pipeline used during training, and performs predictions using multiple trained models:

- **Autoencoder**: Unsupervised anomaly detection
- **Reptile Meta-Learner**: Few-shot classification
- **Random Forest**: Supervised classification
- **Isolation Forest**: Anomaly detection (optional)

## Features

- ✅ Real-time Kafka message processing
- ✅ Comprehensive feature extraction (200+ features)
- ✅ Multi-model ensemble predictions
- ✅ Anomaly detection and classification
- ✅ Results storage in Cassandra
- ✅ REST API for on-demand predictions
- ✅ Batch processing support
- ✅ Prometheus metrics
- ✅ Health checks

## Architecture

```
Kafka (drone_raw_data)
    ↓
Preprocessing Pipeline
    ↓
Feature Extraction (200+ features)
    ↓
Model Ensemble:
  - Autoencoder (anomaly)
  - Reptile (classification)
  - Random Forest (classification)
  - Isolation Forest (anomaly)
    ↓
Ensemble Prediction
    ↓
Kafka (drone_inference_results) + Cassandra
```

## API Endpoints

### Health & Status
- `GET /health` - Health check
- `GET /ready` - Readiness check
- `GET /stats` - Service statistics
- `GET /metrics` - Prometheus metrics

### Predictions
- `POST /predict` - Single log prediction
- `GET /predict/{log_id}` - Get prediction results
- `POST /batch/predict` - Batch predictions
- `GET /batch/status` - Batch processing status

## Configuration

Environment variables:

```bash
# Service
SERVICE_NAME=inference-service
ENVIRONMENT=production
API_PORT=8006
LOG_LEVEL=INFO

# Kafka
KAFKA_BOOTSTRAP_SERVERS=kafka:29092
KAFKA_CONSUMER_GROUP=inference-group
KAFKA_INPUT_TOPIC=drone_raw_data
KAFKA_OUTPUT_TOPIC=drone_inference_results

# Cassandra
CASSANDRA_HOSTS=cassandra
CASSANDRA_PORT=9042
CASSANDRA_KEYSPACE=drone_monitoring

# Models
MODEL_PATH=models/final_pipeline
BATCH_SIZE=100
```

## Usage

### Docker Compose

```bash
docker-compose up inference-service
```

### Local Development

```bash
cd inference-service
pip install -r requirements.txt
python main.py
```

### API Examples

**Single Prediction:**
```bash
curl -X POST http://localhost:8006/predict \
  -H "Content-Type: application/json" \
  -d '{
    "log_id": "flight_001",
    "log_data": {
      "sensor_accel": {"x": [0.1, 0.2], "y": [0.1, 0.2], "z": [9.8, 9.8]},
      "battery_status": {"voltage_v": [16.8, 16.7]},
      "duration_s": 120
    }
  }'
```

**Batch Prediction:**
```bash
curl -X POST http://localhost:8006/batch/predict \
  -H "Content-Type: application/json" \
  -d '{
    "logs": [
      {"log_id": "flight_001", "log_data": {...}},
      {"log_id": "flight_002", "log_data": {...}}
    ]
  }'
```

## Models

The service loads models from `models/final_pipeline/`:

- `autoencoder.pth` - PyTorch autoencoder
- `reptile.pth` - PyTorch Reptile meta-learner
- `random_forest.pkl` - Scikit-learn Random Forest
- `isolation_forest.pkl` - Scikit-learn Isolation Forest (optional)
- `scaler.pkl` - Feature scaler
- `label_encoder.pkl` - Label encoder
- `feature_names.txt` - Feature names

## Preprocessing

The service extracts 200+ features from raw logs:

- **Sensor Data**: Accelerometer, gyroscope, magnetometer, barometer
- **Attitude**: Quaternions, roll/pitch/yaw rates
- **Position**: Local/global position, altitude, heading
- **Velocity**: 3D velocity, acceleration
- **Battery**: Voltage, current, remaining, temperature
- **GPS**: Satellites, fix type, accuracy
- **RC**: Signal strength, channels
- **Motors**: Actuator outputs
- **Estimator**: Innovation tests, covariances
- **Environmental**: Wind, air pressure, temperature
- **System**: CPU, RAM, failsafe status
- **Derived**: Jerk, severity score, energy consumption

## Ensemble Prediction

The service combines predictions from multiple models:

**Classification:**
- Voting between Reptile and Random Forest
- Confidence averaging

**Anomaly Detection:**
- Union of Autoencoder and Isolation Forest
- Score averaging

## Monitoring

Prometheus metrics available at `/metrics`:

- `inference_total` - Total inferences
- `inference_success_total` - Successful inferences
- `inference_error_total` - Failed inferences
- `inference_duration_seconds` - Inference time histogram
- `preprocessing_duration_seconds` - Preprocessing time histogram
- `models_loaded` - Number of loaded models

## Performance

- **Preprocessing**: ~10-50ms per log
- **Inference**: ~5-20ms per log
- **Total**: ~15-70ms per log
- **Throughput**: ~15-65 logs/second (single instance)

## Development

### Training Models

```bash
# Preprocess data
python scripts/comprehensive_preprocessing.py

# Train models
python scripts/train_final_models.py
```

### Testing

```bash
# Test preprocessing
python -c "from preprocessor import LogPreprocessor; p = LogPreprocessor(); print(p.extract_features({}))"

# Test inference
curl http://localhost:8006/health
```

## Troubleshooting

**Models not loading:**
- Check MODEL_PATH environment variable
- Ensure models exist in the specified path
- Check file permissions

**Preprocessing errors:**
- Validate input log format
- Check for required fields
- Review feature extraction logs

**Kafka connection issues:**
- Verify KAFKA_BOOTSTRAP_SERVERS
- Check Kafka is running
- Verify topic names

**Cassandra errors:**
- Check CASSANDRA_HOSTS
- Ensure keyspace exists
- Verify table schema

## License

MIT
