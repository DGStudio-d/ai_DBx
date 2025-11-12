"""
Kafka consumer wrapper for inference service
"""
import logging
import json
from typing import List, Dict, Any, Optional
from kafka import KafkaConsumer
from kafka.errors import KafkaError

logger = logging.getLogger(__name__)


class KafkaConsumerWrapper:
    """Wrapper for Kafka consumer"""
    
    def __init__(
        self,
        bootstrap_servers: str,
        group_id: str,
        topics: List[str],
        auto_offset_reset: str = 'latest'
    ):
        self.bootstrap_servers = bootstrap_servers
        self.group_id = group_id
        self.topics = topics
        
        self.consumer = KafkaConsumer(
            *topics,
            bootstrap_servers=bootstrap_servers,
            group_id=group_id,
            auto_offset_reset=auto_offset_reset,
            enable_auto_commit=True,
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
            key_deserializer=lambda m: m.decode('utf-8') if m else None
        )
        
        logger.info(f"Kafka consumer initialized for topics: {topics}")
    
    def poll(self, timeout: float = 1.0, max_records: int = 100) -> List[Dict[str, Any]]:
        """
        Poll for messages
        
        Args:
            timeout: Timeout in seconds
            max_records: Maximum number of records to return
            
        Returns:
            List of message dictionaries
        """
        try:
            records = self.consumer.poll(
                timeout_ms=int(timeout * 1000),
                max_records=max_records
            )
            
            messages = []
            for topic_partition, msgs in records.items():
                for msg in msgs:
                    messages.append(msg.value)
            
            return messages
            
        except KafkaError as e:
            logger.error(f"Kafka poll error: {e}")
            return []
    
    def close(self):
        """Close the consumer"""
        if self.consumer:
            self.consumer.close()
            logger.info("Kafka consumer closed")
