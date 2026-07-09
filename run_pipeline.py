import pandas as pd
from simulate import generate_cubesat_data, generate_ev_fleet_data
from features import engineer_features, chi2_feature_selection
from detect import split_data, train_ensemble_detectors, train_isolation_forest_baseline, evaluate_all
from forecast import arima_forecast, forecast_deviation_scores


def run_domain(name, df, sensor_cols, group_col=None):
    print(f"\n=== {name} ===")

    featured = engineer_features(df, sensor_cols, group_col=group_col)
    feature_cols = [c for c in featured.columns if c not in ["label", "timestamp", "vehicle_id"]]
    X = featured[feature_cols]
    y = featured["label"]

    selected_cols, scores = chi2_feature_selection(X, y, k=20)
    print(f"Top features: {selected_cols[:10]}")

    X_train, X_test, y_train, y_test = split_data(X[selected_cols], y)

    models = train_ensemble_detectors(X_train, y_train)
    iso_model = train_isolation_forest_baseline(X_train)

    results = evaluate_all(models, iso_model, X_test, y_test)
    results_df = pd.DataFrame(results).T
    print(results_df)

    primary_sensor = sensor_cols[0]
    series = df[primary_sensor].values
    forecast_vals, actual_vals = arima_forecast(series)
    residual, flags, threshold = forecast_deviation_scores(actual_vals, forecast_vals)
    print(f"ARIMA forecast deviation flags: {flags.sum()} of {len(flags)} points above threshold {threshold:.3f}")

    return results_df, (residual, flags, threshold)


def main():
    cubesat_df = generate_cubesat_data(n_samples=8000)
    cubesat_sensors = ["voltage", "temperature", "solar_current", "gyro_x", "gyro_y", "gyro_z"]
    cubesat_results, cubesat_forecast = run_domain("CubeSat Telemetry", cubesat_df, cubesat_sensors)

    ev_df = generate_ev_fleet_data(n_vehicles=6, n_samples_per_vehicle=1500)
    ev_sensors = ["soc", "motor_temp", "control_loop_error", "speed"]
    ev_results, ev_forecast = run_domain("EV Fleet Telemetry", ev_df, ev_sensors, group_col="vehicle_id")

    print("\n=== Cross-Domain Comparison ===")
    comparison = pd.concat(
        {"cubesat": cubesat_results, "ev_fleet": ev_results}, axis=0
    )
    print(comparison)
    return comparison


if __name__ == "__main__":
    main()
