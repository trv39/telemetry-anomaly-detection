import numpy as np
from simulate import generate_cubesat_data, generate_ev_fleet_data
from forecast import SequenceForecaster, forecast_deviation_scores
from visualize import plot_forecast_vs_actual


def run_lstm_domain(name, series, seq_len=30, epochs=15, model_type="lstm"):
    print(f"\n=== {name}: {model_type.upper()} forecaster ===")

    n_train = int(len(series) * 0.8)
    train_series = series[:n_train]
    test_series = series[n_train - seq_len:]

    mean, std = train_series.mean(), train_series.std()
    train_norm = (train_series - mean) / std
    test_norm = (test_series - mean) / std

    forecaster = SequenceForecaster(model_type=model_type, seq_len=seq_len)
    history = forecaster.fit(train_norm, epochs=epochs)
    print(f"final train loss: {history['train_loss'][-1]:.4f}, val loss: {history['val_loss'][-1]:.4f}")

    preds_norm = forecaster.predict(test_norm)
    preds = preds_norm * std + mean
    actual = test_series[seq_len:]

    residual, flags, threshold = forecast_deviation_scores(actual, preds)
    print(f"flagged {flags.sum()} of {len(flags)} points as anomalies (threshold={threshold:.3f})")

    fig = plot_forecast_vs_actual(actual, preds, residual, flags, threshold, f"{name} ({model_type.upper()})")
    return fig, residual, flags


def main():
    cubesat_df = generate_cubesat_data(n_samples=8000)
    run_lstm_domain("CubeSat Voltage", cubesat_df["voltage"].values, model_type="lstm")

    ev_df = generate_ev_fleet_data(n_vehicles=1, n_samples_per_vehicle=4000)
    run_lstm_domain("EV Motor Temp", ev_df["motor_temp"].values, model_type="gru")


if __name__ == "__main__":
    main()
