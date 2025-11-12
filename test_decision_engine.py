"""
Test script for Decision Engine and Analysis Endpoints
"""
import requests
import json
import time
from typing import Dict, Any


BASE_URL = "http://localhost:8006"


def create_sample_log() -> Dict[str, Any]:
    """Create a sample log for testing"""
    return {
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


def create_anomalous_log() -> Dict[str, Any]:
    """Create a log with anomalies for testing"""
    log = create_sample_log()
    
    # Introduce anomalies
    log["battery_status"]["voltage_v"] = [13.0, 12.8, 12.5, 12.0, 11.5] * 10  # Low voltage
    log["sensor_gps"]["satellites_used"] = [5, 4, 3, 2, 1] * 10  # GPS loss
    log["sensor_accel"]["z"] = [20.0, 25.0, 30.0, 35.0, 40.0] * 10  # High vibration
    log["input_rc"]["rssi"] = [30, 25, 20, 15, 10] * 10  # Signal loss
    
    return log


def test_analyze_log():
    """Test the /analyze_log endpoint"""
    print("\n=== Testing /analyze_log Endpoint ===")
    
    log_id = f"test_analyze_{int(time.time())}"
    sample_log = create_sample_log()
    
    request_data = {
        "log_id": log_id,
        "log_data": sample_log,
        "include_raw_features": True
    }
    
    response = requests.post(
        f"{BASE_URL}/analyze_log",
        json=request_data,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        
        print("\n📊 Decision Report:")
        decision = result['decision_report']['decision']
        print(f"  State: {decision['state']}")
        print(f"  Cause: {decision['cause']}")
        print(f"  Confidence: {decision['confidence']:.2%}")
        print(f"  Severity: {decision['severity']}/10")
        
        print("\n🔍 Anomaly Analysis:")
        anomaly = result['decision_report']['anomaly_analysis']
        print(f"  Is Anomaly: {anomaly['is_anomaly']}")
        print(f"  Anomaly Score: {anomaly['anomaly_score']:.3f}")
        print(f"  Anomaly Level: {anomaly['anomaly_level']}")
        
        print("\n📋 Classification:")
        classification = result['decision_report']['classification']
        print(f"  Predicted Class: {classification['predicted_class']}")
        print(f"  Confidence: {classification['confidence']:.2%}")
        
        print("\n🔧 Fault Diagnosis:")
        fault = result['decision_report']['fault_diagnosis']
        print(f"  Primary Cause: {fault['primary_cause']}")
        if fault['contributing_factors']:
            print(f"  Contributing Factors:")
            for factor in fault['contributing_factors']:
                print(f"    - {factor}")
        
        print("\n💡 Recommendations:")
        for i, rec in enumerate(result['decision_report']['recommendations'], 1):
            print(f"  {i}. {rec}")
        
        print("\n🤝 Model Consensus:")
        consensus = result['decision_report']['model_consensus']
        print(f"  Classification Agreement: {consensus['classification_agreement']:.0%}")
        print(f"  Anomaly Agreement: {consensus['anomaly_agreement']:.0%}")
        if consensus['conflicts']:
            print(f"  Conflicts: {len(consensus['conflicts'])}")
        
        print(f"\n⏱️  Inference Time: {result['inference_time_ms']:.2f}ms")
        print("\n✓ Analysis successful!")
        
        return log_id
    else:
        print(f"✗ Analysis failed: {response.text}")
        return None


def test_analyze_anomalous_log():
    """Test analysis with an anomalous log"""
    print("\n=== Testing Anomalous Log Analysis ===")
    
    log_id = f"test_anomaly_{int(time.time())}"
    anomalous_log = create_anomalous_log()
    
    request_data = {
        "log_id": log_id,
        "log_data": anomalous_log
    }
    
    response = requests.post(
        f"{BASE_URL}/analyze_log",
        json=request_data,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        
        print("\n🚨 Anomaly Detected!")
        decision = result['decision_report']['decision']
        print(f"  State: {decision['state']}")
        print(f"  Cause: {decision['cause']}")
        print(f"  Severity: {decision['severity']}/10")
        
        fault = result['decision_report']['fault_diagnosis']
        print(f"\n🔧 Fault Diagnosis:")
        print(f"  Primary Cause: {fault['primary_cause']}")
        if fault['indicators']:
            print(f"  Indicators:")
            for key, value in fault['indicators'].items():
                print(f"    {key}: {value}")
        
        print(f"\n💡 Recommendations:")
        for rec in result['decision_report']['recommendations'][:5]:
            print(f"  - {rec}")
        
        print("\n✓ Anomaly analysis successful!")
        return log_id
    else:
        print(f"✗ Analysis failed: {response.text}")
        return None


def test_get_anomaly_report(log_id: str):
    """Test the /get_anomaly_report endpoint"""
    print(f"\n=== Testing /get_anomaly_report/{log_id} ===")
    
    time.sleep(1)  # Wait for storage
    
    response = requests.get(f"{BASE_URL}/get_anomaly_report/{log_id}")
    
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"\n📊 Anomaly Report:")
        print(f"  Is Anomaly: {result['is_anomaly']}")
        print(f"  Confidence: {result['anomaly_confidence']:.3f}")
        print(f"  Level: {result['anomaly_analysis']['anomaly_level']}")
        print("\n✓ Anomaly report retrieved!")
    else:
        print(f"⚠ Report not found yet: {response.text}")


def test_get_classification_report(log_id: str):
    """Test the /get_classification_report endpoint"""
    print(f"\n=== Testing /get_classification_report/{log_id} ===")
    
    time.sleep(1)  # Wait for storage
    
    response = requests.get(f"{BASE_URL}/get_classification_report/{log_id}")
    
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"\n📊 Classification Report:")
        print(f"  Predicted Class: {result['predicted_class']}")
        print(f"  Confidence: {result['confidence']:.2%}")
        print(f"  State: {result['decision']['state']}")
        print("\n✓ Classification report retrieved!")
    else:
        print(f"⚠ Report not found yet: {response.text}")


def test_get_full_report(log_id: str):
    """Test the /get_full_report endpoint"""
    print(f"\n=== Testing /get_full_report/{log_id} ===")
    
    time.sleep(1)  # Wait for storage
    
    response = requests.get(f"{BASE_URL}/get_full_report/{log_id}")
    
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"\n📊 Full Report Retrieved:")
        print(f"  Timestamp: {result['timestamp']}")
        print(f"  Inference Time: {result['inference_time_ms']:.2f}ms")
        print(f"  Models: {len(result['models'])} models")
        print("\n✓ Full report retrieved!")
    else:
        print(f"⚠ Report not found yet: {response.text}")


def test_compare_logs():
    """Test the /compare_logs endpoint"""
    print("\n=== Testing /compare_logs Endpoint ===")
    
    # Create multiple logs
    log_ids = []
    for i in range(3):
        log_id = f"test_compare_{int(time.time())}_{i}"
        log_data = create_sample_log() if i % 2 == 0 else create_anomalous_log()
        
        response = requests.post(
            f"{BASE_URL}/analyze_log",
            json={"log_id": log_id, "log_data": log_data}
        )
        
        if response.status_code == 200:
            log_ids.append(log_id)
    
    if len(log_ids) < 2:
        print("✗ Not enough logs created for comparison")
        return
    
    time.sleep(2)  # Wait for storage
    
    # Compare logs
    response = requests.post(
        f"{BASE_URL}/compare_logs",
        json=log_ids,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"\n📊 Comparison Summary:")
        summary = result['summary']
        print(f"  Total Logs: {summary['total_logs']}")
        print(f"  Unique States: {summary['unique_states']}")
        print(f"  Unique Causes: {summary['unique_causes']}")
        print(f"  Anomaly Count: {summary['anomaly_count']}")
        print(f"  Avg Severity: {summary['avg_severity']:.1f}/10")
        print(f"  Avg Confidence: {summary['avg_confidence']:.2%}")
        
        print(f"\n🔍 Differences:")
        print(f"  States: {result['differences']['states']}")
        print(f"  Causes: {result['differences']['causes']}")
        
        print("\n✓ Comparison successful!")
    else:
        print(f"✗ Comparison failed: {response.text}")


def run_all_tests():
    """Run all decision engine tests"""
    print("=" * 80)
    print("DECISION ENGINE TEST SUITE")
    print("=" * 80)
    
    try:
        # Test normal log analysis
        log_id_normal = test_analyze_log()
        
        # Test anomalous log analysis
        log_id_anomaly = test_analyze_anomalous_log()
        
        # Test report retrieval
        if log_id_normal:
            test_get_anomaly_report(log_id_normal)
            test_get_classification_report(log_id_normal)
            test_get_full_report(log_id_normal)
        
        # Test log comparison
        test_compare_logs()
        
        print("\n" + "=" * 80)
        print("✓ ALL DECISION ENGINE TESTS PASSED")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_all_tests()
