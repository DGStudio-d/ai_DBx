"""
Configuration management for Inference Service
"""
import os
from dataclasses import dataclass
from typing import List


@dataclass
class ServiceConfig:
    """Service configuration"""
    service_name: str = "inference-service"
    environment: str = "production"
    api_port: int = 8006
    log_level: str = "INFO"


@dataclass
class KafkaConfig:
    """Kafka configuration"""
    bootstrap_servers: str = "localhost:9092"
    consumer_group: str = "inference-group"
    input_topic: str = "drone_raw_data"
    output_topic: str = "drone_inference_results"
    
    def get_servers_list(self) -> List[str]:
        return [s.strip() for s in self.bootstrap_servers.split(',')]


@dataclass
class CassandraConfig:
    """Cassandra configuration"""
    hosts: str = "localhost"
    port: int = 9042
    keyspace: str = "drone_monitoring"
    
    def get_hosts_list(self) -> List[str]:
        return [h.strip() for h in self.hosts.split(',')]


@dataclass
class InferenceConfig:
    """Inference configuration"""
    model_path: str = "models/final_pipeline"
    batch_size: int = 100
    preprocessing_timeout: float = 5.0
    inference_timeout: float = 2.0


@dataclass
class Config:
    """Main configuration"""
    service: ServiceConfig
    kafka: KafkaConfig
    cassandra: CassandraConfig
    inference: InferenceConfig


def load_config() -> Config:
    """Load configuration from environment variables"""
    
    service = ServiceConfig(
        service_name=os.getenv('SERVICE_NAME', 'inference-service'),
        environment=os.getenv('ENVIRONMENT', 'production'),
        api_port=int(os.getenv('API_PORT', '8006')),
        log_level=os.getenv('LOG_LEVEL', 'INFO')
    )
    
    kafka = KafkaConfig(
        bootstrap_servers=os.getenv('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092'),
        consumer_group=os.getenv('KAFKA_CONSUMER_GROUP', 'inference-group'),
        input_topic=os.getenv('KAFKA_INPUT_TOPIC', 'drone_raw_data'),
        output_topic=os.getenv('KAFKA_OUTPUT_TOPIC', 'drone_inference_results')
    )
    
    cassandra = CassandraConfig(
        hosts=os.getenv('CASSANDRA_HOSTS', 'localhost'),
        port=int(os.getenv('CASSANDRA_PORT', '9042')),
        keyspace=os.getenv('CASSANDRA_KEYSPACE', 'drone_monitoring')
    )
    
    inference = InferenceConfig(
        model_path=os.getenv('MODEL_PATH', 'models/final_pipeline'),
        batch_size=int(os.getenv('BATCH_SIZE', '100')),
        preprocessing_timeout=float(os.getenv('PREPROCESSING_TIMEOUT', '5.0')),
        inference_timeout=float(os.getenv('INFERENCE_TIMEOUT', '2.0'))
    )
    
    return Config(
        service=service,
        kafka=kafka,
        cassandra=cassandra,
        inference=inference
    )
