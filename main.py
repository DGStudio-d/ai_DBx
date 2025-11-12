"""
Inference Service - Real-time log processing with trained models
Consumes logs from Kafka, applies preprocessing, and performs predictions
"""
import os
import sys
import logging
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

# Add shared module to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from shared.logging_config import setup_logging
from config import load_config
from inference_service import InferenceService
from routes import health_router, predict_router, batch_router, analyze_router
import routes.health as health_module
import routes.predict as predict_module
import routes.batch as batch_module
import routes.analyze as analyze_module

# Load configuration
config = load_config()

# Setup logging
setup_logging(
    service_name=config.service.service_name,
    log_level=config.service.log_level
)

logger = logging.getLogger(__name__)

# Global inference service instance
inference_service = None
background_task = None


async def process_messages_loop():
    """Background task to continuously process Kafka messages."""
    logger.info("Starting Kafka message processing loop")
    
    while True:
        try:
            if inference_service and inference_service.is_running:
                # Process a batch of messages
                count = inference_service.process_batch(
                    timeout=1.0,
                    max_messages=config.inference.batch_size
                )
                
                if count > 0:
                    logger.debug(f"Processed {count} messages")
                else:
                    # No messages, sleep briefly
                    await asyncio.sleep(0.5)
            else:
                await asyncio.sleep(1.0)
                
        except Exception as e:
            logger.error(f"Error in message processing loop: {e}", exc_info=True)
            await asyncio.sleep(5.0)  # Back off on error


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events."""
    global inference_service, background_task
    
    # Startup
    logger.info(f"Starting {config.service.service_name}")
    logger.info(f"Environment: {config.service.environment}")
    logger.info(f"API Port: {config.service.api_port}")
    logger.info(f"Kafka Brokers: {config.kafka.bootstrap_servers}")
    logger.info(f"Kafka Input Topic: {config.kafka.input_topic}")
    logger.info(f"Kafka Output Topic: {config.kafka.output_topic}")
    logger.info(f"Model Path: {config.inference.model_path}")
    
    try:
        # Initialize inference service
        inference_service = InferenceService(
            kafka_bootstrap_servers=config.kafka.bootstrap_servers,
            kafka_consumer_group=config.kafka.consumer_group,
            kafka_input_topic=config.kafka.input_topic,
            kafka_output_topic=config.kafka.output_topic,
            cassandra_hosts=config.cassandra.get_hosts_list(),
            cassandra_port=config.cassandra.port,
            cassandra_keyspace=config.cassandra.keyspace,
            model_path=config.inference.model_path
        )
        
        # Set service reference in route modules
        health_module.set_inference_service(inference_service)
        predict_module.set_inference_service(inference_service)
        batch_module.set_inference_service(inference_service)
        analyze_module.set_inference_service(inference_service)
        
        # Start the service
        inference_service.start()
        
        # Start background message processing
        background_task = asyncio.create_task(process_messages_loop())
        
        logger.info("Inference service started successfully")
        
    except Exception as e:
        logger.error(f"Failed to start service: {e}", exc_info=True)
        raise
    
    yield
    
    # Shutdown
    logger.info(f"Shutting down {config.service.service_name}")
    
    # Cancel background task
    if background_task:
        background_task.cancel()
        try:
            await background_task
        except asyncio.CancelledError:
            pass
    
    # Stop inference service
    if inference_service:
        inference_service.stop()
    
    logger.info("Service shutdown complete")


# Create FastAPI application
app = FastAPI(
    title="Inference Service",
    description="Real-time drone log inference with trained ML models",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(health_router)
app.include_router(predict_router)
app.include_router(batch_router)
app.include_router(analyze_router)


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": config.service.service_name,
        "version": "1.0.0",
        "status": "running",
        "models_loaded": inference_service.models_loaded if inference_service else False
    }


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=config.service.api_port,
        reload=config.service.environment == "development"
    )
