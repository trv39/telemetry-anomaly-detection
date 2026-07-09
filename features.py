import numpy as np
import pandas as pd


def engineer_features(df, sensor_cols, group_col=None, window_sizes=(5, 15, 30)):
    df = df.copy()
    grouped = df.groupby(group_col) if group_col else [(None, df)]
    out_frames = []

    for _, g in grouped:
        g = g.copy()
        for col in sensor_cols:
            for w in window_sizes:
                g[f"{col}_roll_mean_{w}"] = g[col].rolling(w, min_periods=1).mean()
                g[f"{col}_roll_std_{w}"] = g[col].rolling(w, min_periods=1).std().fillna(0)
            g[f"{col}_rate_of_change"] = g[col].diff().fillna(0)
            g[f"{col}_zscore"] = (g[col] - g[col].mean()) / (g[col].std() + 1e-8)

        for i in range(len(sensor_cols)):
            for j in range(i + 1, len(sensor_cols)):
                a, b = sensor_cols[i], sensor_cols[j]
                g[f"corr_{a}_{b}"] = g[a].rolling(15, min_periods=2).corr(g[b]).fillna(0)

        out_frames.append(g)

    return pd.concat(out_frames, ignore_index=True)


def chi2_feature_selection(X, y, k=20):
    from sklearn.feature_selection import SelectKBest, chi2
    from sklearn.preprocessing import MinMaxScaler

    X_pos = MinMaxScaler().fit_transform(X)
    k = min(k, X.shape[1])
    selector = SelectKBest(chi2, k=k)
    selector.fit(X_pos, y)
    selected_cols = X.columns[selector.get_support()]
    scores = pd.Series(selector.scores_, index=X.columns).sort_values(ascending=False)
    return list(selected_cols), scores
