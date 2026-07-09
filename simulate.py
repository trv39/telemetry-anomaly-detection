import numpy as np
import pandas as pd


def generate_cubesat_data(n_samples=10000, orbit_period=90, fault_rate=0.02, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples)
    orbit_phase = 2 * np.pi * t / orbit_period

    voltage = 7.4 + 0.3 * np.sin(orbit_phase) + rng.normal(0, 0.05, n_samples)
    temperature = 20 + 15 * np.sin(orbit_phase + np.pi / 4) + rng.normal(0, 1.0, n_samples)
    solar_current = np.clip(1.2 + 1.0 * np.sin(orbit_phase), 0, None) + rng.normal(0, 0.05, n_samples)
    gyro_x = 0.02 * np.sin(orbit_phase * 3) + rng.normal(0, 0.01, n_samples)
    gyro_y = 0.02 * np.cos(orbit_phase * 3) + rng.normal(0, 0.01, n_samples)
    gyro_z = rng.normal(0, 0.01, n_samples)

    label = np.zeros(n_samples, dtype=int)
    n_faults = int(n_samples * fault_rate)
    fault_starts = rng.choice(np.arange(50, n_samples - 100), size=n_faults, replace=False)

    for start in fault_starts:
        fault_type = rng.integers(0, 4)
        duration = rng.integers(5, 40)
        end = min(start + duration, n_samples)
        if fault_type == 0:
            voltage[start:end] -= rng.uniform(1.0, 2.5)
        elif fault_type == 1:
            temperature[start:end] += rng.uniform(15, 40)
        elif fault_type == 2:
            solar_current[start:end] *= rng.uniform(0.1, 0.4)
        else:
            gyro_x[start:end] += rng.uniform(0.3, 0.8)
            gyro_y[start:end] += rng.uniform(0.3, 0.8)
        label[start:end] = 1

    df = pd.DataFrame({
        "timestamp": t,
        "voltage": voltage,
        "temperature": temperature,
        "solar_current": solar_current,
        "gyro_x": gyro_x,
        "gyro_y": gyro_y,
        "gyro_z": gyro_z,
        "label": label,
    })
    return df


def generate_ev_fleet_data(n_vehicles=10, n_samples_per_vehicle=2000, fault_rate=0.02, seed=42):
    rng = np.random.default_rng(seed)
    frames = []

    for vid in range(n_vehicles):
        t = np.arange(n_samples_per_vehicle)
        trip_cycle = 2 * np.pi * t / 300

        soc = np.clip(90 - 0.015 * t + 5 * np.sin(trip_cycle), 0, 100) + rng.normal(0, 0.5, n_samples_per_vehicle)
        motor_temp = 40 + 20 * np.abs(np.sin(trip_cycle)) + rng.normal(0, 1.5, n_samples_per_vehicle)
        control_loop_error = rng.normal(0, 0.02, n_samples_per_vehicle)
        speed = np.clip(60 * np.abs(np.sin(trip_cycle / 2)), 0, None) + rng.normal(0, 2, n_samples_per_vehicle)

        label = np.zeros(n_samples_per_vehicle, dtype=int)
        n_faults = int(n_samples_per_vehicle * fault_rate)
        fault_starts = rng.choice(np.arange(50, n_samples_per_vehicle - 100), size=n_faults, replace=False)

        for start in fault_starts:
            fault_type = rng.integers(0, 3)
            duration = rng.integers(5, 30)
            end = min(start + duration, n_samples_per_vehicle)
            if fault_type == 0:
                soc[start:end] -= rng.uniform(5, 15)
            elif fault_type == 1:
                motor_temp[start:end] += rng.uniform(20, 50)
            else:
                control_loop_error[start:end] += rng.uniform(0.3, 1.0)
            label[start:end] = 1

        frames.append(pd.DataFrame({
            "vehicle_id": vid,
            "timestamp": t,
            "soc": soc,
            "motor_temp": motor_temp,
            "control_loop_error": control_loop_error,
            "speed": speed,
            "label": label,
        }))

    return pd.concat(frames, ignore_index=True)
