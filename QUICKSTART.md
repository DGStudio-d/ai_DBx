# Inference Service - Quick Start Guide

Get the inference service up and running in 5 minutes!

## Prerequisites

- Docker and Docker Compose installed
- Trained models in `models/final_pipeline/`
- Kafka and Cassandra running (via docker-compose)

## Step 1: Train Models (if not already done)

```bash
# Preprocess logs
python scripts/comprehensive_preprocessing.py

# Train models
python scripts/train_final_models.py
```

This creates models in `models/final_pipeline/`.

## Step 2: Start the Service

```bash
# Start all services including inference-service
docker-compose up -d

# Or start just the inference service
docker-compose up -d inference-service

# Check logs
docker-compose logs -f inference-service
```

## Step 3: Verify Service is Running

```bash
# Health check
curl http://localhost:8006/health

# Expected output:
# {
#   "status": "healthy",
#   "service": "inference-service",
#   "models_loaded": true
# }
```

## Step 4: Test Prediction

```bash
# Run test script
cd inference-service
python test_service.py
```

Or manually test:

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
        "remaining": [0.9, 0.85, 0.8]
      }
    }
  }'
```

## Step 5: Monitor

```bash
# View metrics
curl http://localhost:8006/metrics

# View stats
curl http://localhost:8006/stats

# View Grafana dashboard
open http://localhost:3000
```

## Common Issues

### Models Not Loading

```bash
# Check models exist
ls -la models/final_pipeline/

# Check container can access models
docker exec inference-service ls -la /app/models/final_pipeline/
```

### Service Not Ready

```bash
# Check logs for errors
docker-compose logs inference-service

# Restart service
docker-compose restart inference-service
```

### Kafka Connection Failed

```bash
# Check Kafka is running
docker-compose ps kafka

# Restart Kafka
docker-compose restart kafka
```

## Next Steps

- Read [README.md](README.md) for detailed documentation
- Read [DEPLOYMENT.md](DEPLOYMENT.md) for production deployment
- Configure monitoring in Grafana
- Set up alerting for anomalies
- Scale the service for production load

## Architecture Overview

```
Raw Logs (Kafka) → Preprocessing → Feature Extraction → Models → Results (Kafka + Cassandra)
                                                          ↓
                                                    - Autoencoder
                                                    - Reptile
                                                    - Random Forest
                                                    - Isolation Forest
```

## API Endpoints

- `GET /health` - Health check
- `GET /ready` - Readiness check
- `GET /stats` - Service statistics
- `POST /predict` - Single prediction
- `POST /batch/predict` - Batch predictions
- `GET /predict/{log_id}` - Get results
- `GET /metrics` - Prometheus metrics

## Support

For issues:
1. Check logs: `docker-compose logs inference-service`
2. Check health: `curl http://localhost:8006/health`
3. Run tests: `python test_service.py`
4. Review documentation: README.md

Happy inferencing! 🚀
