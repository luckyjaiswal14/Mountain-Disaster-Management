"""Lightweight MLP (Keras): Dense64-ReLU-BatchNorm-Dropout0.2 -> Dense32-ReLU-Dropout0.2 -> sigmoid; Adam 1e-3, BCE, class weights,
early stopping on a validation split made of whole spatial BLOCKS of the training fold, max 100 epochs, batch 32.
Imputation and standardisation are fitted on the inner-training part only (no validation or test statistics).
EXPLORATORY rule: with fewer than `min_train_positives` training positives the model reports exploratory=True and the ensembles drop it.
"""
from __future__ import annotations

import logging

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

log = logging.getLogger("mlp")


class MLPModel:
    def __init__(self, name, features, hidden=(64, 32), dropout=0.2, lr=1e-3, max_epochs=100, batch_size=32, patience=10,
                 val_block_share=0.2, min_train_positives=150, seed=42):
        self.name, self.features, self.hidden, self.dropout, self.lr = name, list(features), tuple(hidden), dropout, lr
        self.max_epochs, self.batch_size, self.patience, self.val_share = max_epochs, batch_size, patience, val_block_share
        self.min_pos, self.seed = min_train_positives, seed
        self.exploratory, self.epochs_run_, self.used_validation_ = None, None, None

    def _build(self, n_in):
        import keras
        from keras import layers
        keras.utils.set_random_seed(self.seed)
        m = keras.Sequential([layers.Input((n_in,)), layers.Dense(self.hidden[0], activation="relu"), layers.BatchNormalization(),
                              layers.Dropout(self.dropout), layers.Dense(self.hidden[1], activation="relu"), layers.Dropout(self.dropout),
                              layers.Dense(1, activation="sigmoid")])
        m.compile(optimizer=keras.optimizers.Adam(self.lr), loss="binary_crossentropy")
        return m

    def _split(self, blocks, y):
        rng = np.random.default_rng(self.seed)
        u = np.unique(blocks)
        for _ in range(20):
            val_blocks = set(rng.choice(u, max(1, int(round(self.val_share * len(u)))), replace=False))
            va = np.array([b in val_blocks for b in blocks])
            if len(np.unique(y[va])) == 2 and len(np.unique(y[~va])) == 2:
                return ~va, va
        return None, None

    def fit(self, df, y, sample_weight=None):
        import keras
        y = np.asarray(y).astype(float)
        self.exploratory = bool(y.sum() < self.min_pos)
        X = df[self.features].astype(float).to_numpy()
        tr, va = self._split(df["block_id"].to_numpy(), y)
        self.used_validation_ = tr is not None
        fit_idx = tr if tr is not None else np.ones(len(y), bool)
        self.imp = SimpleImputer(strategy="median").fit(X[fit_idx])       # statistics from the inner-training rows only
        self.sc = StandardScaler().fit(self.imp.transform(X[fit_idx]))
        T = lambda a: self.sc.transform(self.imp.transform(a))
        pos = max(y[fit_idx].sum(), 1)
        cw = {0: 1.0, 1: float((y[fit_idx] == 0).sum() / pos)}
        self.model = self._build(X.shape[1])
        kw = dict(batch_size=self.batch_size, verbose=0, class_weight=cw, shuffle=True)
        if sample_weight is not None:
            log.warning("MLP ignores sample_weight together with class_weight; use the tree models for the road-reweighted experiment")
        if self.used_validation_:
            cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=self.patience, restore_best_weights=True)]
            h = self.model.fit(T(X[tr]), y[tr], validation_data=(T(X[va]), y[va]), epochs=self.max_epochs, callbacks=cb, **kw)
        else:
            log.warning("no valid block validation split: training a fixed 30 epochs without early stopping")
            h = self.model.fit(T(X), y, epochs=min(30, self.max_epochs), **kw)
        self.epochs_run_ = len(h.history["loss"])
        return self

    def predict_proba(self, df):
        X = df[self.features].astype(float).to_numpy()
        return self.model.predict(self.sc.transform(self.imp.transform(X)), verbose=0).ravel()

    score = predict_proba
