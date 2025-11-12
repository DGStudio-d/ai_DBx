# Inference Service Deployment Guide

## Prerequisites

1. **Trained Models**: Ensure models are trained and available in `models/final_pipeline/`
2. **Kafka**: Running and accessible
3. **Cassandra**: Running with `drone_monitoring` keyspace
4. **Docker**: For containerized deployment

## Training Models

Before deploying the inference service, train the models:

```bash
# 1. Download and preprocess logs
python scripts/comprehensive_preprocessing.py \
  --ulg-dir data/downloaded \
  --output data/processed/comprehensive_features.csv

# 2. Engineer features
python scripts/feature_engineering.py

# 3. Train final models
python scripts/train_final_models.py
```

This will create models in `models/final_pipeline/`:
- autoencoder.pth
- reptile.pth
- random_forest.pkl
- scaler.pkl
- label_encoder.pkl
- feature_names.txt

## Deployment Options

### Option 1: Docker Compose (Recommended)

```bash
# Build and start the service
docker-compose up -d inference-service

# Check logs
docker-compose logs -f inference-service

# Check health
curl http://localhost:8006/health
```

### Option 2: Standalone Docker

```bash
# Build image
docker build -t inference-service:latest -f inference-service/Dockerfile .

# Run container
docker run -d \
  --name inference-service \
  --network drone-network \
  -p 8006:8006 \
  -e KAFKA_BOOTSTRAP_SERVERS=kafka:29092 \
  -e CASSANDRA_HOSTS=cassandra \
  -e MODEL_PATH=/app/models/final_pipeline \
  -v $(pwd)/models:/app/models:ro \
  inference-service:latest

# Check logs
docker logs -f inference-service
```

### Option 3: Local Development

```bash
# Install dependencies
cd inference-service
pip install -r requirements.txt

# Set environment variables
export KAFKA_BOOTSTRAP_SERVERS=localhost:9092
export CASSANDRA_HOSTS=localhost
export MODEL_PATH=../models/final_pipeline

# Run service
python main.py
```

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| SERVICE_NAME | inference-service | Service name |
| ENVIRONMENT | production | Environment (dev/prod) |
| API_PORT | 8006 | API port |
| LOG_LEVEL | INFO | Logging level |
| KAFKA_BOOTSTRAP_SERVERS | localhost:9092 | Kafka brokers |
| KAFKA_CONSUMER_GROUP | inference-group | Consumer group |
| KAFKA_INPUT_TOPIC | drone_raw_data | Input topic |
| KAFKA_OUTPUT_TOPIC | drone_inference_results | Output topic |
| CASSANDRA_HOSTS | localhost | Cassandra hosts |
| CASSANDRA_PORT | 9042 | Cassandra port |
| CASSANDRA_KEYSPACE | drone_monitoring | Keyspace |
| MODEL_PATH | models/final_pipeline | Model directory |
| BATCH_SIZE | 100 | Batch size |

### Kafka Topics

Ensure these topics exist:

```bash
# Create input topic
kafka-topics --create \
  --bootstrap-server localhost:9092 \
  --topic drone_raw_data \
  --partitions 3 \
  --replication-factor 1

# Create output topic
kafka-topics --create \
  --bootstrap-server localhost:9092 \
  --topic drone_inference_results \
  --partitions 3 \
  --replication-factor 1
```

### Cassandra Schema

The service auto-creates tables, but you can create manually:

```sql
CREATE KEYSPACE IF NOT EXISTS drone_monitoring
WITH replication = {'class': 'SimpleStrategy', 'replication_factor': 1};

USE drone_monitoring;

CREATE TABLE IF NOT EXISTS inference_results (
    log_id text,
    timestamp timestamp,
    predicted_class text,
    confidence double,
    is_anomaly boolean,
    anomaly_confidence double,
    inference_time_ms double,
    results_json text,
    PRIMARY KEY (log_id, timestamp)
) WITH CLUSTERING ORDER BY (timestamp DESC);
```

## Verification

### 1. Health Check

```bash
curl http://localhost:8006/health
```

Expected response:
```json
{
  "status": "healthy",
  "service": "inference-service",
  "models_loaded": true
}
```

### 2. Readiness Check

```bash
curl http://localhost:8006/ready
```

### 3. Service Stats

```bash
curl http://localhost:8006/stats
```

### 4. Test Prediction

```bash
curl -X POST http://localhost:8006/predict \
  -H "Content-Type: application/json" \
  -d '{
    "log_id": "test_001",
    "log_data": {
      "duration_s": 120,
      "sensor_accel": {
        "x": [0.1, 0.2, 0.15],
        "y": [0.1, 0.2, 0.15],
        "z": [9.8, 9.8, 9.8]
      },
      "battery_status": {
        "voltage_v": [16.8, 16.7, 16.6],
        "current_a": [5.0, 5.1, 5.0],
        "remaining": [0.9, 0.85, 0.8]
      },
      "vehicle_local_position": {
        "x": [0, 1, 2],
        "y": [0, 1, 2],
        "z": [-10, -10, -10],
        "vx": [0.5, 0.5, 0.5],
        "vy": [0.5, 0.5, 0.5],
        "vz": [0, 0, 0]
      }
    }
  }'
```

## Monitoring

### Prometheus Metrics

Access metrics at: http://localhost:8006/metrics

Key metrics:
- `inference_total` - Total inferences
- `inference_success_total` - Successful inferences
- `inference_error_total` - Failed inferences
- `inference_duration_seconds` - Inference latency
- `preprocessing_duration_seconds` - Preprocessing latency

### Grafana Dashboard

Import the dashboard from `grafana/dashboards/inference-service.json`

### Logs

```bash
# Docker Compose
docker-compose logs -f inference-service

# Docker
docker logs -f inference-service

# Local
tail -f logs/inference-service.log
```

## Scaling

### Horizontal Scaling

```bash
# Scale to 3 instances
docker-compose up -d --scale inference-service=3
```

Each instance will:
- Join the same Kafka consumer group
- Process different partitions
- Share the load

### Vertical Scaling

Adjust resources in docker-compose.yml:

```yaml
inference-service:
  deploy:
    resources:
      limits:
        cpus: '2'
        memory: 4G
      reservations:
        cpus: '1'
        memory: 2G
```

## Performance Tuning

### Batch Size

Increase for higher throughput:
```bash
BATCH_SIZE=500
```

### Kafka Consumer

Tune consumer settings:
```bash
KAFKA_FETCH_MIN_BYTES=1024
KAFKA_FETCH_MAX_WAIT_MS=500
KAFKA_MAX_POLL_RECORDS=500
```

### Model Optimization

For faster inference:
1. Use GPU if available (set CUDA_VISIBLE_DEVICES)
2. Enable model quantization
3. Use ONNX runtime

## Troubleshooting

### Models Not Loading

```bash
# Check model files exist
ls -la models/final_pipeline/

# Check permissions
chmod -R 755 models/

# Verify model path in container
docker exec inference-service ls -la /app/models/final_pipeline/
```

### Kafka Connection Issues

```bash
# Test Kafka connectivity
docker exec inference-service nc -zv kafka 29092

# Check consumer group
kafka-consumer-groups --bootstrap-server localhost:9092 \
  --group inference-group --describe
```

### Cassandra Connection Issues

```bash
# Test Cassandra connectivity
docker exec inference-service nc -zv cassandra 9042

# Check keyspace
docker exec cassandra cqlsh -e "DESCRIBE KEYSPACE drone_monitoring;"
```

### High Memory Usage

```bash
# Monitor memory
docker stats inference-service

# Reduce batch size
BATCH_SIZE=50

# Limit model cache
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
```

### Slow Inference

```bash
# Check preprocessing time
curl http://localhost:8006/stats

# Profile inference
docker exec inference-service python -m cProfile main.py

# Enable GPU
docker run --gpus all ...
```

## Maintenance

### Update Models

```bash
# 1. Train new models
python scripts/train_final_models.py

# 2. Stop service
docker-compose stop inference-service

# 3. Update models
cp -r models/final_pipeline/* /path/to/production/models/

# 4. Restart service
docker-compose up -d inference-service
```

### Backup Models

```bash
# Backup current models
tar -czf models-backup-$(date +%Y%m%d).tar.gz models/final_pipeline/

# Restore from backup
tar -xzf models-backup-20231115.tar.gz
```

### Log Rotation

Configure log rotation in docker-compose.yml:

```yaml
logging:
  driver: "json-file"
  options:
    max-size: "10m"
    max-file: "3"
```

## Security

### API Authentication

Add JWT authentication:

```python
# In main.py
from fastapi.security import HTTPBearer

security = HTTPBearer()

@app.post("/predict")
async def predict(request: PredictionRequest, token: str = Depends(security)):
    # Verify token
    ...
```

### Network Security

Use Docker networks:

```yaml
networks:
  drone-network:
    driver: bridge
    internal: true  # No external access
```

### Secrets Management

Use Docker secrets or environment files:

```bash
# .env file
KAFKA_USERNAME=user
KAFKA_PASSWORD=secret
CASSANDRA_USERNAME=user
CASSANDRA_PASSWORD=secret
```

## Production Checklist

- [ ] Models trained and validated
- [ ] Kafka topics created
- [ ] Cassandra schema initialized
- [ ] Environment variables configured
- [ ] Health checks passing
- [ ] Monitoring configured
- [ ] Logging configured
- [ ] Backups configured
- [ ] Security hardened
- [ ] Load testing completed
- [ ] Documentation updated

## Support

For issues or questions:
1. Check logs: `docker-compose logs inference-service`
2. Review metrics: http://localhost:8006/metrics
3. Test health: http://localhost:8006/health
4. Check documentation: README.md
