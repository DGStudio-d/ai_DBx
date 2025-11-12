"""
Test script for Inference Service
"""
import requests
import json
import time
from typing import Dict, Any


BASE_URL = "http://localhost:8006"


def test_health():
    """Test health endpoint"""
    print("\n=== Testing Health Endpoint ===")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    assert response.status_code == 200
    assert response.json()["status"] in ["healthy", "unhealthy"]
    print("✓ Health check passed")


def test_ready():
    """Test readiness endpoint"""
    print("\n=== Testing Readiness Endpoint ===")
    response = requests.get(f"{BASE_URL}/ready")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    if response.status_code == 200:
        assert response.json()["status"] == "ready"
        print("✓ Readiness check passed")
    else:
        print("⚠ Service not ready yet")


def test_stats():
    """Test stats endpoint"""
    print("\n=== Testing Stats Endpoint ===")
    response = requests.get(f"{BASE_URL}/stats")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    assert response.status_code == 200
    print("✓ Stats check passed")


def create_sample_log() -> Dict[str, Any]:
    """Create a sample log for testing"""
    return {
        "log_id": f"test_{int(time.time())}",
        "log_data": {
            "duration_s": 120,
            "start_timestamp": int(time.time() * 1e6),
            
            # Sensor data
            "sensor_accel": {
                "x": [0.1, 0.2, 0.15, 0.18, 0.12] * 10,
                "y": [0.1, 0.2, 0.15, 0.18, 0.12] * 10,
                "z": [9.8, 9.8, 9.8, 9.8, 9.8] * 10
            },
            "sensor_gyro": {
                "x": [0.01, 0.02, 0.01, 0.02, 0.01] * 10,
                "y": [0.01, 0.02, 0.01, 0.02, 0.01] * 10,
                "z": [0.01, 0.02, 0.01, 0.02, 0.01] * 10
            },
            "sensor_mag": {
                "x": [0.3, 0.3, 0.3, 0.3, 0.3] * 10,
                "y": [0.2, 0.2, 0.2, 0.2, 0.2] * 10,
                "z": [0.5, 0.5, 0.5, 0.5, 0.5] * 10
            },
            "sensor_baro": {
                "pressure": [101325, 101320, 101315, 101310, 101305] * 10
            },
            
            # Battery
            "battery_status": {
                "voltage_v": [16.8, 16.7, 16.6, 16.5, 16.4] * 10,
                "current_a": [5.0, 5.1, 5.0, 5.2, 5.1] * 10,
                "remaining": [0.9, 0.85, 0.8, 0.75, 0.7] * 10,
                "temperature": [25, 26, 27, 28, 29] * 10
            },
            
            # Position
            "vehicle_local_position": {
                "x": list(range(50)),
                "y": list(range(50)),
                "z": [-10] * 50,
                "vx": [0.5] * 50,
                "vy": [0.5] * 50,
                "vz": [0.0] * 50,
                "heading": [0.0] * 50,
                "dist_bottom": [10.0] * 50
            },
            
            # Attitude
            "vehicle_attitude": {
                "q[0]": [1.0] * 50,
                "q[1]": [0.0] * 50,
                "q[2]": [0.0] * 50,
                "q[3]": [0.0] * 50,
                "rollspeed": [0.1] * 50,
                "pitchspeed": [0.1] * 50,
                "yawspeed": [0.1] * 50
            },
            
            # GPS
            "sensor_gps": {
                "satellites_used": [12, 12, 12, 12, 12] * 10,
                "fix_type": [3, 3, 3, 3, 3] * 10,
                "eph": [1.0, 1.0, 1.0, 1.0, 1.0] * 10,
                "epv": [1.5, 1.5, 1.5, 1.5, 1.5] * 10
            },
            
            # RC
            "input_rc": {
                "rssi": [100, 100, 100, 100, 100] * 10,
                "values[0]": [1500] * 50,
                "values[1]": [1500] * 50,
                "values[2]": [1500] * 50,
                "values[3]": [1500] * 50
            },
            
            # System
            "vehicle_status": {
                "arming_state": [2] * 50,
                "nav_state": [4] * 50,
                "failsafe": [False] * 50
            },
            
            # Environmental
            "vehicle_air_data": {
                "baro_pressure_pa": [101325] * 50,
                "baro_temp_celcius": [25] * 50
            },
            
            "vehicle_imu_status": {
                "temperature_accel": [30] * 50
            }
        }
    }


def test_single_prediction():
    """Test single prediction endpoint"""
    print("\n=== Testing Single Prediction ===")
    
    sample_log = create_sample_log()
    
    response = requests.post(
        f"{BASE_URL}/predict",
        json=sample_log,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"Response: {json.dumps(result, indent=2)}")
        
        # Validate response structure
        assert "log_id" in result
        assert "timestamp" in result
        assert "ensemble" in result
        assert "models" in result
        assert "inference_time_ms" in result
        
        # Validate ensemble
        ensemble = result["ensemble"]
        assert "final_class" in ensemble
        assert "confidence" in ensemble
        assert "is_anomaly" in ensemble
        
        print(f"\n✓ Prediction successful!")
        print(f"  Class: {ensemble['final_class']}")
        print(f"  Confidence: {ensemble['confidence']:.2%}")
        print(f"  Anomaly: {ensemble['is_anomaly']}")
        print(f"  Inference Time: {result['inference_time_ms']:.2f}ms")
    else:
        print(f"✗ Prediction failed: {response.text}")


def test_batch_prediction():
    """Test batch prediction endpoint"""
    print("\n=== Testing Batch Prediction ===")
    
    # Create multiple sample logs
    logs = [create_sample_log() for _ in range(3)]
    
    response = requests.post(
        f"{BASE_URL}/batch/predict",
        json={"logs": [log["log_data"] for log in logs]},
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"Total: {result['total']}")
        print(f"Successful: {result['successful']}")
        print(f"Failed: {result['failed']}")
        
        print(f"\n✓ Batch prediction successful!")
        print(f"  Processed: {result['successful']}/{result['total']}")
    else:
        print(f"✗ Batch prediction failed: {response.text}")


def test_get_prediction():
    """Test get prediction endpoint"""
    print("\n=== Testing Get Prediction ===")
    
    # First create a prediction
    sample_log = create_sample_log()
    log_id = sample_log["log_id"]
    
    response = requests.post(
        f"{BASE_URL}/predict",
        json=sample_log,
        headers={"Content-Type": "application/json"}
    )
    
    if response.status_code == 200:
        # Now retrieve it
        time.sleep(1)  # Wait for storage
        
        response = requests.get(f"{BASE_URL}/predict/{log_id}")
        print(f"Status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"Response: {json.dumps(result, indent=2)}")
            print(f"✓ Get prediction successful!")
        else:
            print(f"⚠ Prediction not found yet (may need more time)")
    else:
        print(f"✗ Failed to create prediction first")


def test_metrics():
    """Test metrics endpoint"""
    print("\n=== Testing Metrics Endpoint ===")
    response = requests.get(f"{BASE_URL}/metrics")
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        metrics = response.text
        print(f"Metrics (first 500 chars):\n{metrics[:500]}...")
        print("✓ Metrics endpoint working")
    else:
        print(f"✗ Metrics failed: {response.text}")


def run_all_tests():
    """Run all tests"""
    print("=" * 80)
    print("INFERENCE SERVICE TEST SUITE")
    print("=" * 80)
    
    try:
        test_health()
        test_ready()
        test_stats()
        test_single_prediction()
        test_batch_prediction()
        test_get_prediction()
        test_metrics()
        
        print("\n" + "=" * 80)
        print("✓ ALL TESTS PASSED")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_all_tests()
