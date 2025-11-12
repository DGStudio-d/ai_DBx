"""
Inference Service Core - Handles model loading, preprocessing, and predictions
"""
import logging
import json
import time
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime

from kafka_consumer import KafkaConsumerWrapper
from kafka_producer import KafkaProducerWrapper
from cassandra_client import CassandraClient
from preprocessor import LogPreprocessor
from metrics import InferenceMetrics
from decision_engine import DecisionEngine

logger = logging.getLogger(__name__)


class Autoencoder(nn.Module):
    """Autoencoder for anomaly detection"""
    def __init__(self, input_dim, encoding_dim=64):
        super(Autoencoder, self).__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.2),
            nn.Linear(128, encoding_dim),
            nn.ReLU(),
            nn.BatchNorm1d(encoding_dim)
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, input_dim),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
    
    def encode(self, x):
        return self.encoder(x)


class ReptileMetaLearner(nn.Module):
    """Reptile meta-learning model"""
    def __init__(self, input_dim, num_classes=4):
        super(ReptileMetaLearner, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),
            
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        return self.network(x)


class InferenceService:
    """Main inference service for real-time predictions"""
    
    def __init__(
        self,
        kafka_bootstrap_servers: str,
        kafka_consumer_group: str,
        kafka_input_topic: str,
        kafka_output_topic: str,
        cassandra_hosts: List[str],
        cassandra_port: int,
        cassandra_keyspace: str,
        model_path: str
    ):
        self.kafka_bootstrap_servers = kafka_bootstrap_servers
        self.kafka_consumer_group = kafka_consumer_group
        self.kafka_input_topic = kafka_input_topic
        self.kafka_output_topic = kafka_output_topic
        
        # Initialize components
        self.consumer = None
        self.producer = None
        self.cassandra = None
        self.preprocessor = LogPreprocessor()
        self.metrics = InferenceMetrics()
        self.decision_engine = DecisionEngine()
        
        # Model components
        self.model_path = Path(model_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.models_loaded = False
        
        # Models
        self.autoencoder = None
        self.reptile = None
        self.random_forest = None
        self.isolation_forest = None
        self.scaler = None
        self.label_encoder = None
        self.feature_names = []
        self.anomaly_threshold = None
        
        # State
        self.is_running = False
        
        # Initialize connections
        self._init_kafka()
        self._init_cassandra(cassandra_hosts, cassandra_port, cassandra_keyspace)
        self._load_models()
    
    def _init_kafka(self):
        """Initialize Kafka consumer and producer"""
        try:
            self.consumer = KafkaConsumerWrapper(
                bootstrap_servers=self.kafka_bootstrap_servers,
                group_id=self.kafka_consumer_group,
                topics=[self.kafka_input_topic]
            )
            
            self.producer = KafkaProducerWrapper(
                bootstrap_servers=self.kafka_bootstrap_servers
            )
            
            logger.info("Kafka connections initialized")
        except Exception as e:
            logger.error(f"Failed to initialize Kafka: {e}")
            raise
    
    def _init_cassandra(self, hosts: List[str], port: int, keyspace: str):
        """Initialize Cassandra connection"""
        try:
            self.cassandra = CassandraClient(
                hosts=hosts,
                port=port,
                keyspace=keyspace
            )
            logger.info("Cassandra connection initialized")
        except Exception as e:
            logger.error(f"Failed to initialize Cassandra: {e}")
            raise
    
    def _load_models(self):
        """Load all trained models"""
        try:
            logger.info(f"Loading models from {self.model_path}")
            
            # Load scaler
            scaler_path = self.model_path / "scaler.pkl"
            if scaler_path.exists():
                self.scaler = joblib.load(scaler_path)
                logger.info("✓ Scaler loaded")
            
            # Load feature names
            feature_names_path = self.model_path / "feature_names.txt"
            if feature_names_path.exists():
                with open(feature_names_path, 'r') as f:
                    self.feature_names = [line.strip() for line in f]
                logger.info(f"✓ Feature names loaded ({len(self.feature_names)} features)")
            
            # Load Autoencoder
            ae_path = self.model_path / "autoencoder.pth"
            if ae_path.exists():
                checkpoint = torch.load(ae_path, map_location=self.device)
                input_dim = checkpoint['input_dim']
                encoding_dim = checkpoint['encoding_dim']
                self.anomaly_threshold = checkpoint['threshold']
                
                self.autoencoder = Autoencoder(input_dim, encoding_dim).to(self.device)
                self.autoencoder.load_state_dict(checkpoint['model_state_dict'])
                self.autoencoder.eval()
                logger.info(f"✓ Autoencoder loaded (threshold: {self.anomaly_threshold:.6f})")
            
            # Load Reptile
            reptile_path = self.model_path / "reptile.pth"
            if reptile_path.exists():
                checkpoint = torch.load(reptile_path, map_location=self.device)
                input_dim = checkpoint['input_dim']
                num_classes = checkpoint['num_classes']
                self.label_encoder = checkpoint['label_encoder']
                
                self.reptile = ReptileMetaLearner(input_dim, num_classes).to(self.device)
                self.reptile.load_state_dict(checkpoint['model_state_dict'])
                self.reptile.eval()
                logger.info(f"✓ Reptile loaded ({num_classes} classes)")
            
            # Load Random Forest
            rf_path = self.model_path / "random_forest.pkl"
            if rf_path.exists():
                self.random_forest = joblib.load(rf_path)
                logger.info("✓ Random Forest loaded")
            
            # Load Isolation Forest (if available)
            iso_path = self.model_path / "isolation_forest.pkl"
            if iso_path.exists():
                self.isolation_forest = joblib.load(iso_path)
                logger.info("✓ Isolation Forest loaded")
            
            # Load label encoder if not loaded from Reptile
            if self.label_encoder is None:
                le_path = self.model_path / "label_encoder.pkl"
                if le_path.exists():
                    self.label_encoder = joblib.load(le_path)
                    logger.info("✓ Label encoder loaded")
            
            self.models_loaded = True
            logger.info("All models loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load models: {e}", exc_info=True)
            raise
    
    def preprocess_log(self, log_data: Dict[str, Any]) -> Optional[pd.DataFrame]:
        """Preprocess raw log data into features"""
        try:
            # Extract features using preprocessor
            features = self.preprocessor.extract_features(log_data)
            
            if features is None:
                return None
            
            # Convert to DataFrame
            df = pd.DataFrame([features])
            
            # Ensure all required features are present
            for feature in self.feature_names:
                if feature not in df.columns:
                    df[feature] = 0
            
            # Select only required features in correct order
            df = df[self.feature_names]
            
            # Fill NaN values
            df = df.fillna(df.median())
            
            return df
            
        except Exception as e:
            logger.error(f"Preprocessing error: {e}")
            return None
    
    def predict(self, features: pd.DataFrame) -> Dict[str, Any]:
        """Run inference on preprocessed features"""
        start_time = time.time()
        
        try:
            # Scale features
            features_scaled = self.scaler.transform(features)
            features_tensor = torch.FloatTensor(features_scaled).to(self.device)
            
            results = {
                'timestamp': datetime.utcnow().isoformat(),
                'models': {}
            }
            
            # Autoencoder - Anomaly Detection
            if self.autoencoder is not None:
                with torch.no_grad():
                    reconstructed = self.autoencoder(features_tensor)
                    reconstruction_error = torch.mean(
                        (features_tensor - reconstructed) ** 2, dim=1
                    ).cpu().numpy()[0]
                    
                    is_anomaly = reconstruction_error > self.anomaly_threshold
                    anomaly_score = float(reconstruction_error / self.anomaly_threshold)
                    
                    results['models']['autoencoder'] = {
                        'is_anomaly': bool(is_anomaly),
                        'reconstruction_error': float(reconstruction_error),
                        'anomaly_score': anomaly_score,
                        'threshold': float(self.anomaly_threshold)
                    }
            
            # Reptile - Classification
            if self.reptile is not None:
                with torch.no_grad():
                    outputs = self.reptile(features_tensor)
                    probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]
                    predicted_class = int(torch.argmax(outputs, dim=1).cpu().numpy()[0])
                    
                    class_label = self.label_encoder.inverse_transform([predicted_class])[0]
                    confidence = float(probabilities[predicted_class])
                    
                    results['models']['reptile'] = {
                        'predicted_class': class_label,
                        'confidence': confidence,
                        'probabilities': {
                            self.label_encoder.inverse_transform([i])[0]: float(prob)
                            for i, prob in enumerate(probabilities)
                        }
                    }
            
            # Random Forest - Classification
            if self.random_forest is not None:
                rf_pred = self.random_forest.predict(features_scaled)[0]
                rf_proba = self.random_forest.predict_proba(features_scaled)[0]
                
                class_label = self.label_encoder.inverse_transform([rf_pred])[0]
                confidence = float(rf_proba[rf_pred])
                
                results['models']['random_forest'] = {
                    'predicted_class': class_label,
                    'confidence': confidence,
                    'probabilities': {
                        self.label_encoder.inverse_transform([i])[0]: float(prob)
                        for i, prob in enumerate(rf_proba)
                    }
                }
            
            # Isolation Forest - Anomaly Detection
            if self.isolation_forest is not None:
                iso_pred = self.isolation_forest.predict(features_scaled)[0]
                iso_score = self.isolation_forest.score_samples(features_scaled)[0]
                
                results['models']['isolation_forest'] = {
                    'is_anomaly': bool(iso_pred == -1),
                    'anomaly_score': float(-iso_score),  # Negative for consistency
                    'decision_score': float(iso_score)
                }
            
            # Ensemble prediction
            results['ensemble'] = self._ensemble_prediction(results['models'])
            
            # Generate decision report
            results['decision_report'] = self.decision_engine.merge_results(
                results,
                features.to_dict('records')[0] if features is not None else None
            )
            
            # Record metrics
            inference_time = time.time() - start_time
            self.metrics.record_inference(inference_time)
            
            results['inference_time_ms'] = inference_time * 1000
            
            return results
            
        except Exception as e:
            logger.error(f"Prediction error: {e}", exc_info=True)
            self.metrics.record_error()
            return None
    
    def _ensemble_prediction(self, model_results: Dict[str, Any]) -> Dict[str, Any]:
        """Combine predictions from multiple models"""
        ensemble = {
            'final_class': None,
            'confidence': 0.0,
            'is_anomaly': False,
            'anomaly_confidence': 0.0
        }
        
        # Classification ensemble (voting)
        class_votes = {}
        class_confidences = {}
        
        for model_name in ['reptile', 'random_forest']:
            if model_name in model_results:
                pred_class = model_results[model_name]['predicted_class']
                confidence = model_results[model_name]['confidence']
                
                if pred_class not in class_votes:
                    class_votes[pred_class] = 0
                    class_confidences[pred_class] = []
                
                class_votes[pred_class] += 1
                class_confidences[pred_class].append(confidence)
        
        if class_votes:
            # Get class with most votes
            final_class = max(class_votes, key=class_votes.get)
            ensemble['final_class'] = final_class
            ensemble['confidence'] = np.mean(class_confidences[final_class])
        
        # Anomaly ensemble (any model flags as anomaly)
        anomaly_scores = []
        
        if 'autoencoder' in model_results:
            if model_results['autoencoder']['is_anomaly']:
                ensemble['is_anomaly'] = True
            anomaly_scores.append(model_results['autoencoder']['anomaly_score'])
        
        if 'isolation_forest' in model_results:
            if model_results['isolation_forest']['is_anomaly']:
                ensemble['is_anomaly'] = True
            anomaly_scores.append(model_results['isolation_forest']['anomaly_score'])
        
        if anomaly_scores:
            ensemble['anomaly_confidence'] = np.mean(anomaly_scores)
        
        return ensemble
    
    def process_message(self, message: Dict[str, Any]) -> bool:
        """Process a single Kafka message"""
        try:
            log_id = message.get('log_id', 'unknown')
            
            # Preprocess
            features = self.preprocess_log(message)
            if features is None:
                logger.warning(f"Failed to preprocess log {log_id}")
                self.metrics.record_error()
                return False
            
            # Predict
            results = self.predict(features)
            if results is None:
                logger.warning(f"Failed to predict for log {log_id}")
                return False
            
            # Add metadata
            results['log_id'] = log_id
            results['source'] = message.get('source', 'unknown')
            
            # Send to output topic
            self.producer.send(self.kafka_output_topic, results)
            
            # Store in Cassandra
            self._store_results(log_id, results)
            
            self.metrics.record_success()
            logger.debug(f"Processed log {log_id}: {results['ensemble']['final_class']}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error processing message: {e}", exc_info=True)
            self.metrics.record_error()
            return False
    
    def _store_results(self, log_id: str, results: Dict[str, Any]):
        """Store inference results in Cassandra"""
        try:
            ensemble = results['ensemble']
            
            query = """
                INSERT INTO inference_results (
                    log_id, timestamp, predicted_class, confidence,
                    is_anomaly, anomaly_confidence, inference_time_ms, results_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """
            
            self.cassandra.execute(
                query,
                (
                    log_id,
                    datetime.utcnow(),
                    ensemble['final_class'],
                    ensemble['confidence'],
                    ensemble['is_anomaly'],
                    ensemble['anomaly_confidence'],
                    results['inference_time_ms'],
                    json.dumps(results)
                )
            )
        except Exception as e:
            logger.error(f"Failed to store results: {e}")
    
    def process_batch(self, timeout: float = 1.0, max_messages: int = 100) -> int:
        """Process a batch of messages from Kafka"""
        if not self.is_running:
            return 0
        
        messages = self.consumer.poll(timeout=timeout, max_records=max_messages)
        count = 0
        
        for message in messages:
            if self.process_message(message):
                count += 1
        
        return count
    
    def start(self):
        """Start the inference service"""
        if not self.models_loaded:
            raise RuntimeError("Models not loaded")
        
        self.is_running = True
        logger.info("Inference service started")
    
    def stop(self):
        """Stop the inference service"""
        self.is_running = False
        
        if self.consumer:
            self.consumer.close()
        
        if self.producer:
            self.producer.close()
        
        if self.cassandra:
            self.cassandra.close()
        
        logger.info("Inference service stopped")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get service statistics"""
        return {
            'is_running': self.is_running,
            'models_loaded': self.models_loaded,
            'metrics': self.metrics.get_metrics()
        }
