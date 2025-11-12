"""
Cassandra client for storing inference results
"""
import logging
from typing import List, Any
from cassandra.cluster import Cluster
from cassandra.auth import PlainTextAuthProvider

logger = logging.getLogger(__name__)


class CassandraClient:
    """Cassandra client wrapper"""
    
    def __init__(
        self,
        hosts: List[str],
        port: int = 9042,
        keyspace: str = "drone_monitoring"
    ):
        self.hosts = hosts
        self.port = port
        self.keyspace = keyspace
        
        # Connect to Cassandra
        self.cluster = Cluster(hosts, port=port)
        self.session = self.cluster.connect()
        
        # Create keyspace if not exists
        self._create_keyspace()
        
        # Use keyspace
        self.session.set_keyspace(keyspace)
        
        # Create tables
        self._create_tables()
        
        logger.info(f"Cassandra client initialized for keyspace: {keyspace}")
    
    def _create_keyspace(self):
        """Create keyspace if it doesn't exist"""
        query = f"""
            CREATE KEYSPACE IF NOT EXISTS {self.keyspace}
            WITH replication = {{'class': 'SimpleStrategy', 'replication_factor': 1}}
        """
        self.session.execute(query)
    
    def _create_tables(self):
        """Create required tables"""
        # Inference results table
        query = """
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
            ) WITH CLUSTERING ORDER BY (timestamp DESC)
        """
        self.session.execute(query)
        logger.info("Cassandra tables created/verified")
    
    def execute(self, query: str, parameters: tuple = None):
        """Execute a query"""
        try:
            if parameters:
                self.session.execute(query, parameters)
            else:
                self.session.execute(query)
        except Exception as e:
            logger.error(f"Cassandra query error: {e}")
            raise
    
    def close(self):
        """Close the connection"""
        if self.cluster:
            self.cluster.shutdown()
            logger.info("Cassandra connection closed")
