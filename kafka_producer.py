"""
Kafka producer wrapper for inference service
"""
import logging
import json
from typing import Dict, Any
from kafka import KafkaProducer
from kafka.errors import KafkaError

logger = logging.getLogger(__name__)


class KafkaProducerWrapper:
    """Wrapper for Kafka producer"""
    
    def __init__(self, bootstrap_servers: str):
        self.bootstrap_servers = bootstrap_servers
        
        self.producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode('utf-8'),
            key_serializer=lambda k: k.encode('utf-8') if k else None,
            acks='all',
            retries=3
        )
        
        logger.info("Kafka producer initialized")
    
    def send(self, topic: str, message: Dict[str, Any], key: str = None):
        """
        Send a message to Kafka
        
        Args:
            topic: Topic name
            message: Message dictionary
            key: Optional message key
        """
        try:
            future = self.producer.send(topic, value=message, key=key)
            future.get(timeout=10)  # Wait for send to complete
            logger.debug(f"Message sent to topic {topic}")
            
        except KafkaError as e:
            logger.error(f"Failed to send message to {topic}: {e}")
            raise
    
    def close(self):
        """Close the producer"""
        if self.producer:
            self.producer.flush()
            self.producer.close()
            logger.info("Kafka producer closed")
