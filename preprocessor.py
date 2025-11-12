"""
Log Preprocessor - Extracts features from raw ULG log data
Mirrors the comprehensive_preprocessing.py logic for real-time inference
"""
import logging
import numpy as np
from typing import Dict, Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class LogPreprocessor:
    """Extract features from raw log data for inference"""
    
    def __init__(self):
        self.features = {}
    
    def extract_features(self, log_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Extract comprehensive feature set from log data
        
        Args:
            log_data: Raw log data dictionary
            
        Returns:
            Dictionary of extracted features or None if extraction fails
        """
        try:
            self.features = {
                'log_id': log_data.get('log_id', 'unknown'),
                'timestamp': datetime.utcnow().isoformat()
            }
            
            # Extract all feature categories
            self._extract_basic_info(log_data)
            self._extract_sensor_data(log_data)
            self._extract_attitude_data(log_data)
            self._extract_position_data(log_data)
            self._extract_velocity_data(log_data)
            self._extract_battery_data(log_data)
            self._extract_gps_data(log_data)
            self._extract_rc_data(log_data)
            self._extract_actuator_data(log_data)
            self._extract_estimator_data(log_data)
            self._extract_environmental_data(log_data)
            self._extract_system_data(log_data)
            self._extract_failure_indicators(log_data)
            self._extract_derived_features(log_data)
            
            # Validate features
            if not self._validate_features():
                return None
            
            return self.features
            
        except Exception as e:
            logger.error(f"Feature extraction error: {e}")
            return None
    
    def _validate_features(self) -> bool:
        """Validate extracted features"""
        duration = self.features.get('duration_s', 0)
        if duration <= 0:
            logger.warning(f"Invalid duration: {duration}s")
            return False
        
        # Count null features
        null_count = sum(
            1 for k, v in self.features.items()
            if k not in ['log_id', 'timestamp', 'start_timestamp']
            and (v is None or (isinstance(v, (int, float)) and (np.isnan(v) or v == 0)))
        )
        
        total_count = len(self.features) - 3  # Exclude metadata
        null_percentage = (null_count / total_count * 100) if total_count > 0 else 100
        
        if null_percentage > 50:
            logger.warning(f"Too many null features: {null_percentage:.1f}%")
            return False
        
        return True
    
    def _safe_get(self, data: Dict, key: str, default=0):
        """Safely get value from dictionary"""
        return data.get(key, default) if data else default
    
    def _safe_array_stats(self, data: Dict, key: str) -> Dict[str, float]:
        """Calculate statistics for array data"""
        if not data or key not in data:
            return {'mean': 0, 'std': 0, 'max': 0, 'min': 0}
        
        arr = np.array(data[key])
        if len(arr) == 0:
            return {'mean': 0, 'std': 0, 'max': 0, 'min': 0}
        
        return {
            'mean': float(np.mean(arr)),
            'std': float(np.std(arr)),
            'max': float(np.max(arr)),
            'min': float(np.min(arr))
        }
    
    def _extract_basic_info(self, log_data: Dict):
        """Extract basic flight information"""
        self.features['start_timestamp'] = self._safe_get(log_data, 'start_timestamp')
        self.features['duration_s'] = self._safe_get(log_data, 'duration_s', 1)
    
    def _extract_sensor_data(self, log_data: Dict):
        """Extract IMU sensor data"""
        accel = log_data.get('sensor_accel', {})
        for axis in ['x', 'y', 'z']:
            stats = self._safe_array_stats(accel, axis)
            self.features[f'accel_{axis}_mean'] = stats['mean']
            self.features[f'accel_{axis}_std'] = stats['std']
            self.features[f'accel_{axis}_max'] = stats['max']
            self.features[f'accel_{axis}_min'] = stats['min']
        
        # Vibration magnitude
        if 'x' in accel and 'y' in accel and 'z' in accel:
            accel_mag = np.sqrt(
                np.array(accel['x'])**2 + 
                np.array(accel['y'])**2 + 
                np.array(accel['z'])**2
            )
            self.features['accel_magnitude_mean'] = float(np.mean(accel_mag))
            self.features['accel_magnitude_std'] = float(np.std(accel_mag))
            self.features['max_vibration'] = float(np.max(accel_mag))
        
        # Gyroscope
        gyro = log_data.get('sensor_gyro', {})
        for axis in ['x', 'y', 'z']:
            stats = self._safe_array_stats(gyro, axis)
            self.features[f'gyro_{axis}_mean'] = stats['mean']
            self.features[f'gyro_{axis}_std'] = stats['std']
            self.features[f'gyro_{axis}_max'] = stats['max']
        
        # Magnetometer
        mag = log_data.get('sensor_mag', {})
        for axis in ['x', 'y', 'z']:
            stats = self._safe_array_stats(mag, axis)
            self.features[f'mag_{axis}_mean'] = stats['mean']
            self.features[f'mag_{axis}_std'] = stats['std']
        
        # Barometer
        baro = log_data.get('sensor_baro', {})
        pressure_stats = self._safe_array_stats(baro, 'pressure')
        self.features['pressure_mean'] = pressure_stats['mean']
        self.features['pressure_std'] = pressure_stats['std']
        self.features['pressure_min'] = pressure_stats['min']
        self.features['pressure_max'] = pressure_stats['max']
        self.features['pressure_change'] = pressure_stats['max'] - pressure_stats['min']
    
    def _extract_attitude_data(self, log_data: Dict):
        """Extract attitude data"""
        att = log_data.get('vehicle_attitude', {})
        
        # Quaternion
        for i, axis in enumerate(['q0', 'q1', 'q2', 'q3']):
            stats = self._safe_array_stats(att, f'q[{i}]')
            self.features[f'quat_{axis}_mean'] = stats['mean']
            self.features[f'quat_{axis}_std'] = stats['std']
        
        # Angular rates
        for rate in ['rollspeed', 'pitchspeed', 'yawspeed']:
            stats = self._safe_array_stats(att, rate)
            self.features[f'{rate}_mean'] = stats['mean']
            self.features[f'{rate}_std'] = stats['std']
            self.features[f'{rate}_max'] = stats['max']
        
        # Attitude setpoint
        att_sp = log_data.get('vehicle_attitude_setpoint', {})
        for angle in ['roll_body', 'pitch_body', 'yaw_body']:
            stats = self._safe_array_stats(att_sp, angle)
            angle_name = angle.split('_')[0]
            self.features[f'{angle_name}_setpoint_mean'] = stats['mean']
            self.features[f'{angle_name}_setpoint_max'] = stats['max']
            if angle != 'yaw_body':
                self.features[f'max_{angle_name}_deg'] = np.rad2deg(stats['max'])
    
    def _extract_position_data(self, log_data: Dict):
        """Extract position data"""
        local_pos = log_data.get('vehicle_local_position', {})
        
        # Position
        for axis in ['x', 'y', 'z']:
            stats = self._safe_array_stats(local_pos, axis)
            if axis == 'z':
                self.features['altitude_mean'] = abs(stats['mean'])
                self.features['altitude_std'] = stats['std']
                self.features['altitude_max'] = abs(stats['max'])
                self.features['altitude_min'] = abs(stats['min'])
                self.features['max_altitude_m'] = abs(stats['max'])
                self.features['avg_altitude_m'] = abs(stats['mean'])
            else:
                self.features[f'pos_{axis}_mean'] = stats['mean']
                self.features[f'pos_{axis}_std'] = stats['std']
        
        # Ground distance
        dist_stats = self._safe_array_stats(local_pos, 'dist_bottom')
        if dist_stats['max'] > 0:
            self.features['ground_distance_mean'] = dist_stats['mean']
            self.features['ground_distance_min'] = dist_stats['min']
            self.features['min_ground_distance_m'] = dist_stats['min']
            self.features['avg_ground_distance_m'] = dist_stats['mean']
        
        # Heading
        heading_stats = self._safe_array_stats(local_pos, 'heading')
        self.features['heading_mean'] = heading_stats['mean']
        self.features['heading_std'] = heading_stats['std']
    
    def _extract_velocity_data(self, log_data: Dict):
        """Extract velocity data"""
        local_pos = log_data.get('vehicle_local_position', {})
        
        # Velocity components
        vx_stats = self._safe_array_stats(local_pos, 'vx')
        vy_stats = self._safe_array_stats(local_pos, 'vy')
        vz_stats = self._safe_array_stats(local_pos, 'vz')
        
        self.features['velocity_x_mean'] = vx_stats['mean']
        self.features['velocity_y_mean'] = vy_stats['mean']
        self.features['velocity_z_mean'] = vz_stats['mean']
        self.features['velocity_z_max'] = vz_stats['max']
        
        # Horizontal velocity
        if 'vx' in local_pos and 'vy' in local_pos:
            vx = np.array(local_pos['vx'])
            vy = np.array(local_pos['vy'])
            velocity_xy = np.sqrt(vx**2 + vy**2)
            self.features['velocity_xy_mean'] = float(np.mean(velocity_xy))
            self.features['velocity_xy_max'] = float(np.max(velocity_xy))
            self.features['max_velocity_ms'] = float(np.max(velocity_xy))
            self.features['avg_velocity_ms'] = float(np.mean(velocity_xy))
    
    def _extract_battery_data(self, log_data: Dict):
        """Extract battery data"""
        battery = log_data.get('battery_status', {})
        
        voltage_stats = self._safe_array_stats(battery, 'voltage_v')
        self.features['battery_voltage_mean'] = voltage_stats['mean']
        self.features['battery_voltage_min'] = voltage_stats['min']
        self.features['battery_voltage_max'] = voltage_stats['max']
        self.features['battery_min_voltage'] = voltage_stats['min']
        self.features['battery_voltage_drop'] = voltage_stats['max'] - voltage_stats['min']
        
        current_stats = self._safe_array_stats(battery, 'current_a')
        self.features['battery_current_mean'] = current_stats['mean']
        self.features['battery_current_max'] = current_stats['max']
        
        remaining_stats = self._safe_array_stats(battery, 'remaining')
        self.features['battery_remaining_mean'] = remaining_stats['mean']
        self.features['battery_remaining_min'] = remaining_stats['min']
        self.features['battery_min_remaining'] = remaining_stats['min']
        
        temp_stats = self._safe_array_stats(battery, 'temperature')
        self.features['battery_temp_mean'] = temp_stats['mean']
        self.features['battery_temp_max'] = temp_stats['max']
    
    def _extract_gps_data(self, log_data: Dict):
        """Extract GPS data"""
        gps = log_data.get('sensor_gps', {})
        
        sats_stats = self._safe_array_stats(gps, 'satellites_used')
        self.features['gps_satellites_mean'] = sats_stats['mean']
        self.features['gps_satellites_min'] = sats_stats['min']
        self.features['avg_satellites_x'] = sats_stats['mean']
        self.features['min_satellites'] = sats_stats['min']
        
        fix_stats = self._safe_array_stats(gps, 'fix_type')
        self.features['gps_fix_type_mode'] = fix_stats['mean']
        
        eph_stats = self._safe_array_stats(gps, 'eph')
        self.features['gps_eph_mean'] = eph_stats['mean']
        self.features['gps_eph_max'] = eph_stats['max']
        
        epv_stats = self._safe_array_stats(gps, 'epv')
        self.features['gps_epv_mean'] = epv_stats['mean']
        self.features['gps_epv_max'] = epv_stats['max']
    
    def _extract_rc_data(self, log_data: Dict):
        """Extract RC data"""
        rc = log_data.get('input_rc', {})
        
        rssi_stats = self._safe_array_stats(rc, 'rssi')
        self.features['rc_rssi_mean'] = rssi_stats['mean']
        self.features['rc_rssi_min'] = rssi_stats['min']
        self.features['avg_rssi'] = rssi_stats['mean']
        self.features['min_rssi'] = rssi_stats['min']
        
        # RC channels
        for i in range(8):
            stats = self._safe_array_stats(rc, f'values[{i}]')
            self.features[f'rc_channel_{i}_mean'] = stats['mean']
            self.features[f'rc_channel_{i}_std'] = stats['std']
    
    def _extract_actuator_data(self, log_data: Dict):
        """Extract actuator/motor data"""
        actuator = log_data.get('actuator_outputs', {})
        
        for i in range(8):
            stats = self._safe_array_stats(actuator, f'output[{i}]')
            self.features[f'motor_{i}_mean'] = stats['mean']
            self.features[f'motor_{i}_std'] = stats['std']
            self.features[f'motor_{i}_max'] = stats['max']
    
    def _extract_estimator_data(self, log_data: Dict):
        """Extract estimator status"""
        est_status = log_data.get('estimator_status', {})
        
        # Innovation test ratios
        for i in range(6):
            stats = self._safe_array_stats(est_status, f'innovation_test_ratio[{i}]')
            self.features[f'innovation_test_{i}_mean'] = stats['mean']
            self.features[f'innovation_test_{i}_max'] = stats['max']
        
        # Magnetic field
        mag_stats = self._safe_array_stats(est_status, 'mag_strength_gs')
        self.features['est_mag_strength_mean'] = mag_stats['mean']
        self.features['est_mag_strength_std'] = mag_stats['std']
    
    def _extract_environmental_data(self, log_data: Dict):
        """Extract environmental factors"""
        # Wind
        wind = log_data.get('wind_estimate', {})
        if 'windspeed_north' in wind and 'windspeed_east' in wind:
            wind_n = np.array(wind['windspeed_north'])
            wind_e = np.array(wind['windspeed_east'])
            wind_speed = np.sqrt(wind_n**2 + wind_e**2)
            self.features['wind_speed_mean'] = float(np.mean(wind_speed))
            self.features['wind_speed_max'] = float(np.max(wind_speed))
            self.features['max_wind_speed_ms'] = float(np.max(wind_speed))
            self.features['avg_wind_speed_ms'] = float(np.mean(wind_speed))
        
        # Air data
        air_data = log_data.get('vehicle_air_data', {})
        pressure_stats = self._safe_array_stats(air_data, 'baro_pressure_pa')
        self.features['air_pressure_mean'] = pressure_stats['mean']
        self.features['air_pressure_std'] = pressure_stats['std']
        self.features['avg_pressure_pa'] = pressure_stats['mean']
        self.features['pressure_change_pa'] = pressure_stats['max'] - pressure_stats['min']
        
        temp_stats = self._safe_array_stats(air_data, 'baro_temp_celcius')
        self.features['air_temp_mean'] = temp_stats['mean']
        self.features['air_temp_max'] = temp_stats['max']
        self.features['air_temp_min'] = temp_stats['min']
        
        # IMU temperature
        imu_status = log_data.get('vehicle_imu_status', {})
        imu_temp_stats = self._safe_array_stats(imu_status, 'temperature_accel')
        self.features['imu_temp_mean'] = imu_temp_stats['mean']
        self.features['imu_temp_max'] = imu_temp_stats['max']
        self.features['imu_temp_min'] = imu_temp_stats['min']
        self.features['avg_temperature_c'] = imu_temp_stats['mean']
        self.features['max_temperature_c'] = imu_temp_stats['max']
        self.features['min_temperature_c'] = imu_temp_stats['min']
        
        # Flight duration
        self.features['flight_duration_s'] = self.features.get('duration_s', 0)
    
    def _extract_system_data(self, log_data: Dict):
        """Extract system status"""
        status = log_data.get('vehicle_status', {})
        
        arming_stats = self._safe_array_stats(status, 'arming_state')
        self.features['arming_state_mode'] = arming_stats['mean']
        
        nav_stats = self._safe_array_stats(status, 'nav_state')
        self.features['nav_state_mode'] = nav_stats['mean']
        
        # Failsafe
        if 'failsafe' in status:
            failsafe = np.array(status['failsafe'])
            self.features['failsafe_triggered'] = bool(np.any(failsafe))
            self.features['failsafe_count'] = int(np.sum(failsafe))
            self.features['failsafe_rate'] = float(np.mean(failsafe))
        
        # CPU load
        cpuload = log_data.get('cpuload', {})
        load_stats = self._safe_array_stats(cpuload, 'load')
        self.features['cpu_load_mean'] = load_stats['mean']
        self.features['cpu_load_max'] = load_stats['max']
        
        ram_stats = self._safe_array_stats(cpuload, 'ram_usage')
        self.features['ram_usage_mean'] = ram_stats['mean']
        self.features['ram_usage_max'] = ram_stats['max']
    
    def _extract_failure_indicators(self, log_data: Dict):
        """Extract failure indicators"""
        # Vertical acceleration
        local_pos = log_data.get('vehicle_local_position', {})
        if 'vz' in local_pos:
            vz = np.array(local_pos['vz'])
            vz_diff = np.abs(np.diff(vz))
            self.features['max_vertical_accel'] = float(np.max(vz_diff)) if len(vz_diff) > 0 else 0
            self.features['sudden_landing_events'] = int(np.sum(vz_diff > 5))
        
        # Sensor clipping
        accel = log_data.get('sensor_accel', {})
        if 'clip_counter[0]' in accel:
            clips = np.array(accel['clip_counter[0]'])
            self.features['sensor_clipping_count'] = int(np.max(clips))
        
        # GPS loss
        gps = log_data.get('sensor_gps', {})
        if 'fix_type' in gps:
            fix = np.array(gps['fix_type'])
            self.features['gps_loss_events'] = int(np.sum(fix < 3))
            self.features['gps_loss_rate'] = float(np.mean(fix < 3))
    
    def _extract_derived_features(self, log_data: Dict):
        """Extract derived/calculated features"""
        # Altitude changes
        local_pos = log_data.get('vehicle_local_position', {})
        if 'z' in local_pos:
            altitude = np.abs(np.array(local_pos['z']))
            if len(altitude) > 10:
                initial_alt = np.mean(altitude[:10])
                final_alt = np.mean(altitude[-10:])
                max_alt = np.max(altitude)
                
                self.features['altitude_gain'] = max_alt - initial_alt
                self.features['altitude_loss'] = max_alt - final_alt
                self.features['completed_landing'] = 1 if final_alt < 2 else 0
        
        # Energy consumption
        battery = log_data.get('battery_status', {})
        if 'remaining' in battery:
            remaining = np.array(battery['remaining'])
            if len(remaining) > 1:
                self.features['energy_consumed_pct'] = remaining[0] - remaining[-1]
        
        # Jerk (smoothness)
        if 'vx' in local_pos and 'vy' in local_pos:
            vx = np.array(local_pos['vx'])
            vy = np.array(local_pos['vy'])
            
            if len(vx) > 2:
                ax = np.diff(vx)
                jerk_x = np.diff(ax)
                self.features['jerk_x_mean'] = float(np.mean(np.abs(jerk_x)))
                self.features['jerk_x_max'] = float(np.max(np.abs(jerk_x)))
            
            if len(vy) > 2:
                ay = np.diff(vy)
                jerk_y = np.diff(ay)
                self.features['jerk_y_mean'] = float(np.mean(np.abs(jerk_y)))
                self.features['jerk_y_max'] = float(np.max(np.abs(jerk_y)))
        
        # Severity score
        severity = 0
        if self.features.get('max_vibration', 0) > 10:
            severity += 5
        if self.features.get('battery_min_voltage', 20) < 14:
            severity += 3
        if self.features.get('failsafe_triggered', False):
            severity += 4
        if self.features.get('gps_loss_events', 0) > 0:
            severity += 3
        if self.features.get('sensor_clipping_count', 0) > 0:
            severity += 2
        
        self.features['severity_score'] = severity
