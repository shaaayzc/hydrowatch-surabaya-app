"""Inferensi RainLSTM dengan NumPy, tanpa PyTorch.

Arsitektur (setara kelas PyTorch RainLSTM):
    nn.LSTM(n_features, hidden, num_layers, batch_first=True)
    -> ambil keluaran langkah terakhir
    -> Dropout (tidak aktif saat inferensi) -> Linear(hidden, 16) -> ReLU -> Linear(16, 1)
Urutan gerbang pada bobot PyTorch: input (i), forget (f), cell (g), output (o).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class RainLSTMNumpy:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.w = dict(np.load(model_dir / "rain_lstm_weights.npz"))
        self.meta = json.loads((model_dir / "rain_lstm_meta.json").read_text(encoding="utf-8"))
        self.cfg = self.meta["config"]
        self.window = int(self.cfg["window"])
        self.hidden = int(self.cfg["hidden"])
        self.layers = int(self.cfg["layers"])
        self.mean = np.asarray(self.meta["scaler_mean"], dtype=np.float64)
        self.scale = np.asarray(self.meta["scaler_scale"], dtype=np.float64)

    # ---------- pra-pemrosesan ----------
    def siapkan_fitur(self, data_per_jam: pd.DataFrame) -> tuple[np.ndarray, pd.Timestamp]:
        """Ambil W jam terakhir, cek kontinuitas, bentuk 10 fitur, lalu standarisasi."""
        W = self.window
        d = data_per_jam.sort_values("time").tail(W).copy()
        if len(d) < W:
            raise ValueError(f"Butuh minimal {W} jam data kontinu, tersedia {len(d)}.")
        t = pd.to_datetime(d["time"])
        if (t.diff().dropna() != pd.Timedelta(hours=1)).any():
            raise ValueError("Data input tidak kontinu per jam.")
        need = self.meta["hourly_vars"]
        if d[need].isna().any().any():
            raise ValueError("Ada nilai kosong pada " + ", ".join(c for c in need if d[c].isna().any()))
        f = pd.DataFrame({"precip_log1p": np.log1p(d["precipitation"].clip(lower=0).to_numpy())})
        for c in need[1:]:
            f[c] = d[c].to_numpy(dtype=float)
        f["hour_sin"] = np.sin(2 * np.pi * t.dt.hour / 24).to_numpy()
        f["hour_cos"] = np.cos(2 * np.pi * t.dt.hour / 24).to_numpy()
        f["doy_sin"] = np.sin(2 * np.pi * t.dt.dayofyear / 365.25).to_numpy()
        f["doy_cos"] = np.cos(2 * np.pi * t.dt.dayofyear / 365.25).to_numpy()
        x = (f[self.meta["seq_features"]].to_numpy(dtype=np.float64) - self.mean) / self.scale
        return x.astype(np.float32), t.iloc[-1] + pd.Timedelta(hours=1)

    # ---------- forward pass ----------
    def _forward(self, x: np.ndarray) -> float:
        seq = x.astype(np.float32)                      # (W, n_features)
        H = self.hidden
        for l in range(self.layers):
            Wih, Whh = self.w[f"lstm.weight_ih_l{l}"], self.w[f"lstm.weight_hh_l{l}"]
            b = self.w[f"lstm.bias_ih_l{l}"] + self.w[f"lstm.bias_hh_l{l}"]
            h = np.zeros(H, dtype=np.float32)
            c = np.zeros(H, dtype=np.float32)
            outs = []
            for xt in seq:
                z = Wih @ xt + Whh @ h + b
                i, f, g, o = z[:H], z[H:2 * H], z[2 * H:3 * H], z[3 * H:]
                c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(g)
                h = _sigmoid(o) * np.tanh(c)
                outs.append(h)
            seq = np.stack(outs)                        # masukan untuk lapisan berikutnya
        z = self.w["head.1.weight"] @ seq[-1] + self.w["head.1.bias"]
        z = np.maximum(z, 0.0)
        y = self.w["head.3.weight"] @ z + self.w["head.3.bias"]
        return float(y[0])

    def prediksi_jam_berikutnya(self, data_per_jam: pd.DataFrame) -> tuple[float, pd.Timestamp]:
        x, waktu_target = self.siapkan_fitur(data_per_jam)
        return max(self._forward(x), 0.0), waktu_target
