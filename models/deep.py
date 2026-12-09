"""M7/M8 small deep models. Deliberately tiny: few positives => big nets just overfit."""
import numpy as np

SEQ_LEN = 30
SEQ_STATIC = ["soil_moisture", "vegetation_loss", "human_disturbance_index"]


def make_sequences(panel, daily_rain, seq_len=SEQ_LEN):
    """(N, seq_len, 4): channel 0 = daily rain (mm, log1p) over the trailing window ending on the row date;
    channels 1-3 = soil moisture, vegetation loss, HDI repeated over time.

    NOTE: in the synthetic data the slow features have no real time trend, so the LSTM here cannot learn
    'increasing/decreasing' trends from them. Real data needs genuine monthly series (roadmap M2).
    """
    import pandas as pd
    r = daily_rain.copy(); r["date"] = pd.to_datetime(r["date"])
    start = r["date"].min()
    if not (r["date"].diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("daily rain series must be consecutive days (fill gaps explicitly)")
    arr = np.concatenate([np.zeros(seq_len - 1), r["rain_mm"].to_numpy(float)])
    win = np.lib.stride_tricks.sliding_window_view(arr, seq_len)  # window i ends at day i
    di = (pd.to_datetime(panel["date"]) - start).dt.days.to_numpy()
    if di.min() < 0 or di.max() >= len(win):
        raise ValueError("panel dates fall outside the daily rain series")
    rain = np.log1p(win[di])[:, :, None]
    stat = np.repeat(panel[SEQ_STATIC].to_numpy(float)[:, None, :], seq_len, axis=1)
    return np.concatenate([rain, stat], axis=2).astype("float32")


def fit_seq_scaler(X):
    m, s = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    return m.astype("float32"), s.astype("float32")


def build_lstm(seq_len, n_feat, seed=0):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    m = tf.keras.Sequential([tf.keras.Input((seq_len, n_feat)), tf.keras.layers.LSTM(16),
                             tf.keras.layers.Dropout(0.2), tf.keras.layers.Dense(8, activation="relu"),
                             tf.keras.layers.Dense(1, activation="sigmoid")])
    m.compile("adam", "binary_crossentropy", metrics=[tf.keras.metrics.AUC(name="auc", curve="PR")])
    return m


def build_cnn(shape=(16, 16, 4), seed=0):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    L = tf.keras.layers
    m = tf.keras.Sequential([tf.keras.Input(shape), L.Conv2D(8, 3, activation="relu"), L.MaxPooling2D(),
                             L.Conv2D(16, 3, activation="relu"), L.GlobalAveragePooling2D(),
                             L.Dropout(0.3), L.Dense(16, activation="relu"), L.Dense(1, activation="sigmoid")])
    m.compile("adam", "binary_crossentropy", metrics=[tf.keras.metrics.AUC(name="auc", curve="PR")])
    return m


def fit(model, X, y, Xv, yv, epochs=30, seed=0):
    import tensorflow as tf
    pw = (y == 0).sum() / max(1, y.sum())
    cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)]
    h = model.fit(X, y, validation_data=(Xv, yv), epochs=epochs, batch_size=128, verbose=0,
                  class_weight={0: 1.0, 1: float(min(pw, 10))}, callbacks=cb)
    return len(h.history["loss"])
