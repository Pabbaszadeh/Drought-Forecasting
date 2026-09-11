#!/usr/bin/env python3
import argparse
import gc
import json
import os
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
import xarray as xr
from tensorflow import keras
from tensorflow.keras import layers

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
xr.set_options(file_cache_maxsize=1)

PROJECT_ROOT = Path(os.environ.get("SEED_INPUT_ROOT", "data/raw"))
DEFAULT_FORCING_DIR = str(PROJECT_ROOT / "yearly")
DEFAULT_ET_FILE = str(PROJECT_ROOT / "ELM_EVAPOTRANSPIRATION_2000_2019.nc")
DEFAULT_SM_FILE = str(PROJECT_ROOT / "ELM_SM_2000_2019.nc")
if not os.path.exists(DEFAULT_SM_FILE):
    DEFAULT_SM_FILE = str(PROJECT_ROOT / "ELM_SM_2000-2019.nc")

INPUT_VARS = ["PRECTmms", "TBOT", "WIND", "QBOT", "PSRF", "FSDS", "FLDS"]
ET_CANDIDATES = ["EVAPOTRANSPIRATION", "ET"]
SM_CANDIDATES = ["H2OSOI", "SM", "SOIL_MOISTURE"]

ALIASES = {
    "PSFC": "PSRF", "PS": "PSRF",
    "SWDOWN": "FSDS", "SWRAD": "FSDS",
    "LWDOWN": "FLDS", "LWRAD": "FLDS",
    "PRCP": "PRECTmms", "PRECIP": "PRECTmms", "TP": "PRECTmms",
    "T2M": "TBOT",
    "QV2M": "QBOT", "Q2M": "QBOT", "QAIR": "QBOT",
    "WSPD": "WIND",
}


def _default_window_config():
    model_dir = Path(__file__).resolve().parent.name.lower()
    if "season" in model_dir:
        return 135, 90
    if "month" in model_dir:
        return 45, 30
    return 10, 7


DEFAULT_SEQ_LEN, DEFAULT_HORIZON = _default_window_config()


def _xr_open_dataset_safe(path: str, decode_cf=True) -> xr.Dataset:
    errors = []
    for engine in ("h5netcdf", "scipy"):
        try:
            return xr.open_dataset(path, decode_cf=decode_cf, engine=engine)
        except Exception as exc:
            errors.append((engine, repr(exc)))
    msg = "Failed to open NetCDF without netCDF4. Tried engines:\n" + "\n".join(
        [f"  - {engine}: {err}" for engine, err in errors]
    )
    raise RuntimeError(msg)


def _clear_tf_state():
    keras.backend.clear_session()
    gc.collect()


def _enable_tf_gpu_memory_growth():
    try:
        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass


def _configure_mixed_precision(mode: str) -> bool:
    mode = str(mode).strip().lower()
    has_gpu = bool(tf.config.list_physical_devices("GPU"))
    enable = mode in {"1", "true", "on", "yes"} or (mode == "auto" and has_gpu)
    policy = "mixed_float16" if enable else "float32"
    keras.mixed_precision.set_global_policy(policy)
    print(f"[precision] policy={policy}")
    return enable


def _set_random_seed(seed):
    if seed is None:
        return
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    print(f"[seed] random_seed={seed}")


def _parse_hidden_channels(value):
    if value is None:
        return None
    if isinstance(value, int):
        return int(value)
    text = str(value).strip()
    if not text or text.lower() in {"none", "default", "null"}:
        return None
    if "," in text:
        channels = tuple(int(part.strip()) for part in text.split(",") if part.strip())
        if not channels:
            raise ValueError("hidden_channels list cannot be empty")
        if any(channel <= 0 for channel in channels):
            raise ValueError("hidden_channels values must be positive")
        return channels
    channel = int(text)
    if channel <= 0:
        raise ValueError("hidden_channels must be positive")
    return channel


def _default_filter_count(arch):
    if arch == "seq2seq":
        return 3
    if arch in {"encdec", "autoregressive"}:
        return 2
    raise ValueError(arch)


def _filters_from_hparams(arch, hidden_channels=None, num_convlstm_layers=None):
    hidden = _parse_hidden_channels(hidden_channels)
    if hidden is None and num_convlstm_layers is None:
        return None

    n_layers = _default_filter_count(arch) if num_convlstm_layers is None else int(num_convlstm_layers)
    if n_layers <= 0:
        raise ValueError("num_convlstm_layers must be positive")

    if hidden is None:
        hidden = 64
    if isinstance(hidden, tuple):
        if len(hidden) != n_layers:
            raise ValueError(
                "When hidden_channels is a comma-separated list, its length must match "
                "num_convlstm_layers"
            )
        return hidden
    return tuple([int(hidden)] * n_layers)


def _encdec_decoder_filters(enc_filters):
    return (enc_filters[-1],) + tuple(reversed(enc_filters[:-1]))


def _make_optimizer(learning_rate, weight_decay=None, gradient_clip_norm=None):
    kwargs = {}
    if weight_decay is not None:
        kwargs["weight_decay"] = float(weight_decay)
    if gradient_clip_norm is not None:
        kwargs["global_clipnorm"] = float(gradient_clip_norm)
    try:
        return keras.optimizers.Adam(float(learning_rate), **kwargs)
    except TypeError as exc:
        if "global_clipnorm" in kwargs:
            kwargs["clipnorm"] = kwargs.pop("global_clipnorm")
        try:
            return keras.optimizers.Adam(float(learning_rate), **kwargs)
        except TypeError:
            if weight_decay is not None:
                print(f"[warn] Adam weight_decay unsupported by this Keras build; retrying without it: {exc}")
            kwargs.pop("weight_decay", None)
            return keras.optimizers.Adam(float(learning_rate), **kwargs)


def _maybe_rename_aliases(ds: xr.Dataset) -> xr.Dataset:
    ren = {src: dst for src, dst in ALIASES.items() if src in ds.variables and dst not in ds.variables}
    return ds.rename(ren) if ren else ds


def _ensure_inputs(ds: xr.Dataset) -> xr.Dataset:
    ds = _maybe_rename_aliases(ds)
    keep = [v for v in INPUT_VARS if v in ds.data_vars] + [v for v in ["LATIXY", "LONGXY"] if v in ds.data_vars]
    ds = ds[keep]

    template = ds[keep[0]]
    for var in INPUT_VARS:
        if var not in ds:
            ds[var] = xr.full_like(template, np.nan).astype("float32").rename(var)
    return ds


def _to_day_key(time_values):
    if np.issubdtype(time_values.dtype, np.datetime64):
        return time_values.astype("datetime64[D]")
    return np.array(
        [np.datetime64(f"{t.year:04d}-{t.month:02d}-{t.day:02d}") for t in time_values],
        dtype="datetime64[D]",
    )


def _unique_by_day(obj):
    key = _to_day_key(obj.time.values)
    _, keep = np.unique(key, return_index=True)
    keep = np.sort(keep)
    out = obj.isel(time=keep)
    return out, _to_day_key(out.time.values)


def _elm_bounds_from_targets(et_path, sm_path):
    et_ds = _xr_open_dataset_safe(et_path, decode_cf=True)
    sm_ds = _xr_open_dataset_safe(sm_path, decode_cf=True)
    try:
        lat = et_ds["lat"].values
        lon = et_ds["lon"].values
        if lat.ndim != 1 or lon.ndim != 1:
            lat = sm_ds["lat"].values
            lon = sm_ds["lon"].values
        return float(np.min(lat)), float(np.max(lat)), float(np.min(lon)), float(np.max(lon))
    finally:
        et_ds.close()
        sm_ds.close()


def _compute_nldas_crop_slices(sample_forcing_file, elm_latmin, elm_latmax, elm_lonmin, elm_lonmax, pad_cells=1):
    ds = _xr_open_dataset_safe(sample_forcing_file, decode_cf=True)
    try:
        lat2d = ds["LATIXY"].values
        lon2d = ds["LONGXY"].values
    finally:
        ds.close()

    if lat2d.ndim == 3:
        lat2d = lat2d[0]
    if lon2d.ndim == 3:
        lon2d = lon2d[0]

    mask = (lat2d >= elm_latmin) & (lat2d <= elm_latmax) & (lon2d >= elm_lonmin) & (lon2d <= elm_lonmax)
    ii, jj = np.where(mask)
    if ii.size == 0:
        raise RuntimeError("ELM bounds do not overlap NLDAS grid (check lon convention).")

    i0 = max(int(ii.min()) - pad_cells, 0)
    i1 = min(int(ii.max()) + 1 + pad_cells, lat2d.shape[0])
    j0 = max(int(jj.min()) - pad_cells, 0)
    j1 = min(int(jj.max()) + 1 + pad_cells, lat2d.shape[1])
    return slice(i0, i1), slice(j0, j1)


def _sort_latlon_and_data(lat_src, lon_src, data_t_y_x):
    lat_src = np.asarray(lat_src)
    lon_src = np.asarray(lon_src)
    lat_idx = np.argsort(lat_src)
    lon_idx = np.argsort(lon_src)
    return lat_src[lat_idx], lon_src[lon_idx], data_t_y_x[:, lat_idx, :][:, :, lon_idx]


def _precompute_bilinear_weights(lat_src, lon_src, lat_tgt2d, lon_tgt2d):
    lat_src = np.asarray(lat_src, dtype=np.float64)
    lon_src = np.asarray(lon_src, dtype=np.float64)
    lt = np.asarray(lat_tgt2d, dtype=np.float64).ravel()
    ln = np.asarray(lon_tgt2d, dtype=np.float64).ravel()

    lt = np.clip(lt, lat_src.min(), lat_src.max())
    ln = np.clip(ln, lon_src.min(), lon_src.max())

    i1 = np.searchsorted(lat_src, lt, side="right")
    j1 = np.searchsorted(lon_src, ln, side="right")

    i0 = np.clip(i1 - 1, 0, lat_src.size - 2)
    j0 = np.clip(j1 - 1, 0, lon_src.size - 2)
    i1 = i0 + 1
    j1 = j0 + 1

    lat0 = lat_src[i0]
    lat1 = lat_src[i1]
    lon0 = lon_src[j0]
    lon1 = lon_src[j1]

    dt = np.where((lat1 - lat0) == 0, 0.0, (lt - lat0) / (lat1 - lat0))
    du = np.where((lon1 - lon0) == 0, 0.0, (ln - lon0) / (lon1 - lon0))

    w00 = (1 - dt) * (1 - du)
    w10 = dt * (1 - du)
    w01 = (1 - dt) * du
    w11 = dt * du
    return i0, i1, j0, j1, w00, w10, w01, w11


def _bilinear_regrid_3d(src_3d_time_lat_lon, lat_src, lon_src, lat_tgt2d, lon_tgt2d):
    src = np.asarray(src_3d_time_lat_lon, dtype=np.float32)
    if lat_tgt2d.ndim == 3:
        lat_tgt2d = lat_tgt2d[0]
    if lon_tgt2d.ndim == 3:
        lon_tgt2d = lon_tgt2d[0]

    lat_src_s, lon_src_s, src_s = _sort_latlon_and_data(lat_src, lon_src, src)
    t_steps, _, nx = src_s.shape
    h, w = lat_tgt2d.shape

    i0, i1, j0, j1, w00, w10, w01, w11 = _precompute_bilinear_weights(lat_src_s, lon_src_s, lat_tgt2d, lon_tgt2d)
    idx00 = (i0 * nx + j0).astype(np.int64)
    idx10 = (i1 * nx + j0).astype(np.int64)
    idx01 = (i0 * nx + j1).astype(np.int64)
    idx11 = (i1 * nx + j1).astype(np.int64)

    out = np.empty((t_steps, h * w), dtype=np.float32)
    for t in range(t_steps):
        flat = src_s[t].reshape(-1)
        v00 = flat[idx00]
        v10 = flat[idx10]
        v01 = flat[idx01]
        v11 = flat[idx11]
        nan_mask = (~np.isfinite(v00)) | (~np.isfinite(v10)) | (~np.isfinite(v01)) | (~np.isfinite(v11))
        val = (w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11).astype(np.float32)
        val[nan_mask] = np.nan
        out[t] = val
    return out.reshape(t_steps, h, w)


@tf.keras.utils.register_keras_serializable(package="Custom")
class TakeLastTimestep(layers.Layer):
    def call(self, x):
        return x[:, -1]

    def get_config(self):
        return super().get_config()


@tf.keras.utils.register_keras_serializable(package="Custom")
class TileToHorizon(layers.Layer):
    def __init__(self, horizon: int, **kwargs):
        super().__init__(**kwargs)
        self.horizon = int(horizon)

    def call(self, x):
        return tf.tile(tf.expand_dims(x, axis=1), [1, self.horizon, 1, 1, 1])

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"horizon": self.horizon})
        return cfg


def build_seq2seq(seq_len, h, w, channels, filters=(64, 64, 64), ksize=(7, 7), name="Seq2SeqConvLSTM"):
    inp = layers.Input(shape=(seq_len, h, w, channels), name="input_sequence")
    x = inp
    for i, f in enumerate(filters):
        x = layers.ConvLSTM2D(
            f,
            ksize,
            padding="same",
            activation="tanh",
            return_sequences=True,
            name=f"convlstm_{i + 1}",
        )(x)
    x = TakeLastTimestep(name="take_last")(x)
    out = layers.Conv2D(1, (1, 1), activation="linear", padding="same", name="pred", dtype="float32")(x)
    return keras.Model(inp, out, name=name)


def build_encdec(seq_len, horizon, h, w, channels, enc_filters=(64, 64), dec_filters=(64, 64),
                 ksize=(7, 7), name="EncoderDecoderConvLSTM"):
    inp = layers.Input(shape=(seq_len, h, w, channels), name="input_sequence")
    x = inp
    h_state = c_state = None

    for i, f in enumerate(enc_filters):
        last = i == len(enc_filters) - 1
        x, h_state, c_state = layers.ConvLSTM2D(
            f,
            ksize,
            padding="same",
            activation="tanh",
            return_sequences=not last,
            return_state=True,
            name=f"enc_convlstm_{i + 1}",
        )(x)

    dec_in = TileToHorizon(horizon, name="tile_to_horizon")(x)

    if dec_filters[0] != enc_filters[-1]:
        raise ValueError("encdec requires dec_filters[0] == enc_filters[-1]")

    y = dec_in
    for j, f in enumerate(dec_filters):
        if j == 0:
            y = layers.ConvLSTM2D(
                f,
                ksize,
                padding="same",
                activation="tanh",
                return_sequences=True,
                name=f"dec_convlstm_{j + 1}",
            )(y, initial_state=[h_state, c_state])
        else:
            y = layers.ConvLSTM2D(
                f,
                ksize,
                padding="same",
                activation="tanh",
                return_sequences=True,
                name=f"dec_convlstm_{j + 1}",
            )(y)

    y = TakeLastTimestep(name="take_last")(y)
    out = layers.Conv2D(1, (1, 1), activation="linear", padding="same", name="pred", dtype="float32")(y)
    return keras.Model(inp, out, name=name)


def build_autoregressive(seq_len, horizon, h, w, channels, filters=(64, 64), ksize=(7, 7),
                         name="AutoregressiveConvLSTM"):
    inp = layers.Input(shape=(seq_len, h, w, channels), name="input_sequence")
    x = inp
    h_state = c_state = None

    for i, f in enumerate(filters):
        last = i == len(filters) - 1
        x, h_state, c_state = layers.ConvLSTM2D(
            f,
            ksize,
            padding="same",
            activation="tanh",
            return_sequences=not last,
            return_state=True,
            name=f"enc_convlstm_{i + 1}",
        )(x)

    cur = layers.Conv2D(1, (1, 1), activation="linear", padding="same", name="init_pred")(x)
    dec_cell = layers.ConvLSTM2D(
        filters[-1],
        ksize,
        padding="same",
        activation="tanh",
        return_sequences=False,
        return_state=True,
        name="ar_dec_cell",
    )
    proj = layers.Conv2D(1, (1, 1), activation="linear", padding="same", name="pred", dtype="float32")

    state = [h_state, c_state]
    for t in range(horizon):
        cur_seq = layers.Reshape((1, h, w, 1), name=f"ar_expand_{t + 1}")(cur)
        y, h_state, c_state = dec_cell(cur_seq, initial_state=state)
        state = [h_state, c_state]
        cur = proj(y)

    return keras.Model(inp, cur, name=name)


def build_model(arch, seq_len, horizon, h, w, channels, hidden_channels=None, num_convlstm_layers=None):
    filters = _filters_from_hparams(arch, hidden_channels, num_convlstm_layers)
    if arch == "seq2seq":
        return build_seq2seq(seq_len, h, w, channels, filters=filters) if filters else build_seq2seq(seq_len, h, w, channels)
    if arch == "encdec":
        if filters:
            return build_encdec(seq_len, horizon, h, w, channels, enc_filters=filters, dec_filters=_encdec_decoder_filters(filters))
        return build_encdec(seq_len, horizon, h, w, channels)
    if arch == "autoregressive":
        return build_autoregressive(seq_len, horizon, h, w, channels, filters=filters) if filters else build_autoregressive(seq_len, horizon, h, w, channels)
    raise ValueError(arch)


def make_masked_rmse_loss(target_mu, target_sd):
    mu = tf.constant(float(target_mu), tf.float32)
    sd = tf.constant(float(target_sd if float(target_sd) != 0 else 1e-8), tf.float32)

    def loss(y_true_pack, y_pred):
        y_true_norm = tf.cast(y_true_pack[..., 0:1], tf.float32)
        obs_mask = tf.cast(y_true_pack[..., 1:2], tf.float32)
        yp = tf.cast(y_pred, tf.float32)
        yt = y_true_norm * sd + mu
        yp = yp * sd + mu
        diff2 = tf.square(yp - yt) * obs_mask
        denom = tf.reduce_sum(obs_mask) + 1e-8
        return tf.sqrt(tf.reduce_sum(diff2) / denom)

    return loss


def make_masked_rmse_metric(target_mu, target_sd):
    mu = tf.constant(float(target_mu), tf.float32)
    sd = tf.constant(float(target_sd if float(target_sd) != 0 else 1e-8), tf.float32)

    def metric(y_true_pack, y_pred):
        y_true_norm = tf.cast(y_true_pack[..., 0:1], tf.float32)
        obs_mask = tf.cast(y_true_pack[..., 1:2], tf.float32)
        yp = tf.cast(y_pred, tf.float32)
        yt = y_true_norm * sd + mu
        yp = yp * sd + mu
        diff2 = tf.square(yp - yt) * obs_mask
        denom = tf.reduce_sum(obs_mask) + 1e-8
        return tf.sqrt(tf.reduce_sum(diff2) / denom)

    metric.__name__ = "rmse_phys"
    return metric


def _normalize_input_window(x_raw, x_mu, x_sd, start_idx, seq_len, extra_feature=None):
    x = np.asarray(x_raw[start_idx:start_idx + seq_len], dtype=np.float32)
    if extra_feature is not None:
        extra = np.asarray(extra_feature[start_idx:start_idx + seq_len], dtype=np.float32)[..., None]
        x = np.concatenate([x, extra], axis=-1)
    x = (x - x_mu) / x_sd
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def make_window_datasets(x_raw, x_mu, x_sd, y_phys, split_idx, seq_len, horizon, batch_size,
                         extra_feature=None, num_parallel_calls=1, prefetch_batches=1,
                         max_train_windows=None, max_val_windows=None, random_seed=None):
    t_steps, h, w, base_channels = x_raw.shape
    channels = base_channels + (1 if extra_feature is not None else 0)
    n_windows = t_steps - seq_len - horizon + 1
    if n_windows <= 0:
        raise ValueError("Not enough timesteps for seq_len+horizon")

    first_t = seq_len + horizon - 1
    if split_idx <= first_t:
        raise ValueError(f"split_idx={split_idx} too early; must be > seq_len+horizon-1={first_t}")

    y_train = y_phys[first_t:split_idx]
    y_mu = np.nanmean(y_train).astype(np.float32)
    y_sd = np.nanstd(y_train).astype(np.float32)
    if not np.isfinite(y_sd) or float(y_sd) < 1e-8:
        y_sd = np.float32(1e-8)

    y_norm_filled = np.nan_to_num((y_phys - y_mu) / y_sd, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    obs_mask = np.isfinite(y_phys).astype(np.float32)

    starts = np.arange(n_windows, dtype=np.int32)
    target_indices = starts + first_t
    train_starts = starts[target_indices < split_idx]
    val_starts = starts[target_indices >= split_idx]
    if max_train_windows is not None:
        train_starts = train_starts[: int(max_train_windows)]
    if max_val_windows is not None:
        val_starts = val_starts[: int(max_val_windows)]
    if len(train_starts) == 0 or len(val_starts) == 0:
        raise ValueError(
            f"No train/validation windows after limits: train={len(train_starts)} val={len(val_starts)}"
        )

    print(f"[data] train windows={len(train_starts)} val windows={len(val_starts)}")

    x_mu = np.asarray(x_mu, dtype=np.float32)
    x_sd = np.asarray(x_sd, dtype=np.float32)

    def _slice_example(start_idx_np):
        start_idx = int(start_idx_np)
        x = _normalize_input_window(x_raw, x_mu, x_sd, start_idx, seq_len, extra_feature=extra_feature)
        target_idx = start_idx + first_t
        y = np.empty((h, w, 2), dtype=np.float32)
        y[..., 0] = y_norm_filled[target_idx]
        y[..., 1] = obs_mask[target_idx]
        return x, y

    def _tf_map(start_idx):
        x, y = tf.numpy_function(_slice_example, [start_idx], [tf.float32, tf.float32])
        x.set_shape((seq_len, h, w, channels))
        y.set_shape((h, w, 2))
        return x, y

    train_ds = tf.data.Dataset.from_tensor_slices(train_starts)
    train_ds = train_ds.shuffle(
        buffer_size=min(len(train_starts), 2000),
        seed=None if random_seed is None else int(random_seed),
        reshuffle_each_iteration=True,
    )
    train_ds = train_ds.map(_tf_map, num_parallel_calls=num_parallel_calls).batch(batch_size).prefetch(prefetch_batches)

    val_ds = tf.data.Dataset.from_tensor_slices(val_starts)
    val_ds = val_ds.map(_tf_map, num_parallel_calls=num_parallel_calls).batch(batch_size).prefetch(prefetch_batches)

    return train_ds, val_ds, float(y_mu), float(y_sd)


def _pick_var(ds, candidates):
    for var in candidates:
        if var in ds.data_vars:
            return var
    raise KeyError(f"None of {candidates} found. Have: {list(ds.data_vars)}")


def load_elm_targets(et_path, sm_path):
    et_ds = _xr_open_dataset_safe(et_path, decode_cf=True).sortby("time")
    sm_ds = _xr_open_dataset_safe(sm_path, decode_cf=True).sortby("time")
    try:
        et = et_ds[_pick_var(et_ds, ET_CANDIDATES)].astype("float32")
        sm = sm_ds[_pick_var(sm_ds, SM_CANDIDATES)].astype("float32")
    finally:
        et_ds.close()
        sm_ds.close()

    et_units = (et.attrs.get("units") or "").lower()
    if "mm/s" in et_units or "kg" in et_units:
        et = et * 86400.0
        et.attrs["units"] = "mm/day"
    et = xr.where(et < 0, 0.0, et)

    et, _ = _unique_by_day(et)
    sm, _ = _unique_by_day(sm)
    return et, sm


def _forcing_files(forcing_dir, years):
    files = [os.path.join(forcing_dir, f"clmforc.nldas.{year}.nc") for year in years]
    files = [f for f in files if os.path.exists(f)]
    if not files:
        raise FileNotFoundError("No forcing files found for requested years.")
    return files


def load_nldas_forcing_array(forcing_dir, years, lat_slice, lon_slice):
    files = _forcing_files(forcing_dir, years)

    file_meta = []
    total_steps = 0
    lat2d = lon2d = None
    h = w = None

    for path in files:
        ds = _xr_open_dataset_safe(path, decode_cf=True)
        try:
            ds = _ensure_inputs(ds).sortby("time").isel(lat=lat_slice, lon=lon_slice)
            ds, days = _unique_by_day(ds)
            if lat2d is None:
                lat2d = np.asarray(ds["LATIXY"].values, dtype=np.float32)
                lon2d = np.asarray(ds["LONGXY"].values, dtype=np.float32)
                if lat2d.ndim == 3:
                    lat2d = lat2d[0]
                if lon2d.ndim == 3:
                    lon2d = lon2d[0]
                h, w = lat2d.shape
            steps = int(ds.sizes["time"])
            file_meta.append((path, steps, days))
            total_steps += steps
        finally:
            ds.close()

    x_base = np.empty((total_steps, h, w, len(INPUT_VARS)), dtype=np.float32)
    forcing_days = np.empty((total_steps,), dtype="datetime64[D]")

    offset = 0
    for path, steps, days in file_meta:
        print(f"  loading forcing file: {os.path.basename(path)} ({steps} days)")
        ds = _xr_open_dataset_safe(path, decode_cf=True)
        try:
            ds = _ensure_inputs(ds).sortby("time").isel(lat=lat_slice, lon=lon_slice)
            ds, _ = _unique_by_day(ds)
            for idx, var in enumerate(INPUT_VARS):
                x_base[offset:offset + steps, :, :, idx] = np.asarray(ds[var].values, dtype=np.float32)
        finally:
            ds.close()
        forcing_days[offset:offset + steps] = days
        offset += steps
        gc.collect()

    _, keep = np.unique(forcing_days, return_index=True)
    keep = np.sort(keep)
    if keep.size != forcing_days.size:
        x_base = x_base[keep]
        forcing_days = forcing_days[keep]

    return x_base, forcing_days, lat2d.astype(np.float32), lon2d.astype(np.float32)


def _load_model_compat(model_path):
    custom_objects = {
        "TakeLastTimestep": TakeLastTimestep,
        "Custom>TakeLastTimestep": TakeLastTimestep,
        "TileToHorizon": TileToHorizon,
        "Custom>TileToHorizon": TileToHorizon,
    }
    try:
        return keras.models.load_model(model_path, compile=False, custom_objects=custom_objects, safe_mode=False)
    except TypeError:
        return keras.models.load_model(model_path, compile=False, custom_objects=custom_objects)


def evaluate_kge_best_model(model_path, val_ds, target_mu, target_sd, out_txt):
    import hydroeval as he

    model = _load_model_compat(model_path)
    yt_all = []
    yp_all = []
    mu = float(target_mu)
    sd = float(target_sd if float(target_sd) != 0 else 1e-8)

    try:
        for xb, yb in val_ds:
            pred_norm = model.predict(xb, verbose=0)[..., 0].astype(np.float32)
            y_norm = yb[..., 0].numpy().astype(np.float32)
            mask = yb[..., 1].numpy() > 0.5
            yt = (y_norm * sd + mu).astype(np.float32)
            yp = (pred_norm * sd + mu).astype(np.float32)

            if np.any(mask):
                yt_all.append(yt[mask])
                yp_all.append(yp[mask])
    finally:
        del model
        _clear_tf_state()

    yt = np.concatenate(yt_all) if yt_all else np.array([], dtype=np.float32)
    yp = np.concatenate(yp_all) if yp_all else np.array([], dtype=np.float32)

    if yt.size == 0:
        with open(out_txt, "w") as handle:
            handle.write("KGE = NaN (no valid masked points)\n")
        print(f"[KGE] {out_txt}: NaN (no valid points)")
        return

    kge, r, alpha, beta = he.evaluator(he.kge, yp, yt)
    with open(out_txt, "w") as handle:
        handle.write(f"KGE = {float(kge[0]):.6f}\n")
        handle.write(f"r   = {float(r[0]):.6f}\n")
        handle.write(f"alpha = {float(alpha[0]):.6f}\n")
        handle.write(f"beta  = {float(beta[0]):.6f}\n")
    print(
        f"[KGE] {out_txt}: KGE={float(kge[0]):.4f} "
        f"r={float(r[0]):.4f} alpha={float(alpha[0]):.4f} beta={float(beta[0]):.4f}"
    )


def compute_feature_stats(x_raw, split_idx):
    mu = np.nanmean(x_raw[:split_idx], axis=(0, 1, 2), keepdims=True).astype(np.float32)
    sd = np.nanstd(x_raw[:split_idx], axis=(0, 1, 2), keepdims=True).astype(np.float32)
    sd = np.where(sd < 1e-8, 1e-8, sd).astype(np.float32)
    return mu, sd


def compute_extra_feature_stats(extra_feature, first_t, split_idx):
    train_slice = np.asarray(extra_feature[first_t:split_idx], dtype=np.float32)
    mu = np.asarray(np.nanmean(train_slice), dtype=np.float32)
    sd = np.asarray(np.nanstd(train_slice), dtype=np.float32)
    if not np.isfinite(sd) or float(sd) < 1e-8:
        sd = np.asarray(1e-8, dtype=np.float32)
    return mu.reshape(1, 1, 1, 1), sd.reshape(1, 1, 1, 1)


def build_pred_series_from_best_model(best_path, x_raw, x_mu, x_sd, seq_len, horizon, batch_size, y_mu, y_sd):
    model = _load_model_compat(best_path)
    t_steps, h, w, _ = x_raw.shape
    n_windows = t_steps - seq_len - horizon + 1
    first_t = seq_len + horizon - 1
    sm_pred = np.full((t_steps, h, w), np.nan, dtype=np.float32)

    mu = float(y_mu)
    sd = float(y_sd if float(y_sd) != 0 else 1e-8)
    starts = np.arange(n_windows, dtype=np.int32)

    try:
        for i in range(0, n_windows, batch_size):
            batch_starts = starts[i:i + batch_size]
            xb = np.stack(
                [_normalize_input_window(x_raw, x_mu, x_sd, int(start), seq_len) for start in batch_starts],
                axis=0,
            ).astype(np.float32)
            pred_norm = model.predict(xb, verbose=0)[..., 0].astype(np.float32)
            pred_phys = pred_norm * sd + mu
            for batch_idx, start in enumerate(batch_starts):
                sm_pred[int(start + first_t)] = pred_phys[batch_idx]
    finally:
        del model
        _clear_tf_state()

    return sm_pred


def train_one_target(target_name, arch, x_raw, x_mu, x_sd, y_phys, split_idx, out_dir,
                     seq_len, horizon, epochs, batch_size, input_mu, input_sd,
                     extra_feature=None, num_parallel_calls=1, prefetch_batches=1,
                     learning_rate=1.0e-3, weight_decay=None, gradient_clip_norm=None,
                     early_stopping_patience=10, scheduler="reduce_on_plateau",
                     reduce_lr_patience=5, reduce_lr_factor=0.5, min_lr=1.0e-6,
                     hidden_channels=None, num_convlstm_layers=None,
                     max_train_windows=None, max_val_windows=None, random_seed=None):
    train_ds, val_ds, y_mu, y_sd = make_window_datasets(
        x_raw,
        x_mu,
        x_sd,
        y_phys,
        split_idx,
        seq_len,
        horizon,
        batch_size,
        extra_feature=extra_feature,
        num_parallel_calls=num_parallel_calls,
        prefetch_batches=prefetch_batches,
        max_train_windows=max_train_windows,
        max_val_windows=max_val_windows,
        random_seed=random_seed,
    )

    channels = x_raw.shape[3] + (1 if extra_feature is not None else 0)
    model = build_model(
        arch,
        seq_len,
        horizon,
        x_raw.shape[1],
        x_raw.shape[2],
        channels,
        hidden_channels=hidden_channels,
        num_convlstm_layers=num_convlstm_layers,
    )
    model.compile(
        optimizer=_make_optimizer(learning_rate, weight_decay, gradient_clip_norm),
        loss=make_masked_rmse_loss(y_mu, y_sd),
        metrics=[make_masked_rmse_metric(y_mu, y_sd)],
    )

    best_path = os.path.join(out_dir, f"keras_convlstm_{target_name.lower()}_best.keras")
    norms_path = os.path.join(out_dir, f"keras_convlstm_{target_name.lower()}_norms.npz")

    callbacks = [
        keras.callbacks.ModelCheckpoint(best_path, save_best_only=True, monitor="val_rmse_phys", mode="min", verbose=1),
    ]
    scheduler_name = str(scheduler or "reduce_on_plateau").strip().lower()
    if scheduler_name in {"reduce_on_plateau", "plateau"}:
        callbacks.append(keras.callbacks.ReduceLROnPlateau(
            monitor="val_rmse_phys",
            mode="min",
            factor=float(reduce_lr_factor),
            patience=int(reduce_lr_patience),
            min_lr=float(min_lr),
            verbose=1,
        ))
    elif scheduler_name != "none":
        raise ValueError("scheduler must be 'reduce_on_plateau' or 'none'")
    callbacks.extend([
        keras.callbacks.EarlyStopping(
            monitor="val_rmse_phys",
            mode="min",
            patience=int(early_stopping_patience),
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.TerminateOnNaN(),
    ])

    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=2, callbacks=callbacks).history
    with open(os.path.join(out_dir, f"history_{target_name}.json"), "w") as handle:
        json.dump(history, handle, indent=2)

    np.savez(
        norms_path,
        input_mu=np.asarray(input_mu, dtype=np.float32),
        input_sd=np.asarray(input_sd, dtype=np.float32),
        target_mu=np.asarray(y_mu, dtype=np.float32),
        target_sd=np.asarray(y_sd, dtype=np.float32),
    )

    print(f"[{target_name}] saved best model -> {best_path}")
    print(f"[{target_name}] saved norms -> {norms_path}")

    del model
    _clear_tf_state()

    evaluate_kge_best_model(best_path, val_ds, y_mu, y_sd, os.path.join(out_dir, f"KGE_{target_name}.txt"))

    del train_ds
    del val_ds
    gc.collect()
    return best_path, y_mu, y_sd


def _write_train_manifest(args, years, mixed_precision_enabled):
    manifest = {
        "arch": args.arch,
        "forcing_dir": args.forcing_dir,
        "et_file": args.et,
        "sm_file": args.sm,
        "out_dir": os.path.abspath(args.out_dir),
        "years": years,
        "split_date": args.split_date,
        "seq_len": int(args.seq_len),
        "horizon": int(args.horizon),
        "batch_size": int(args.batch_size),
        "epochs": int(args.epochs),
        "targets": [t.strip().upper() for t in args.targets.split(",") if t.strip()],
        "use_sm_feature": int(args.use_sm_feature),
        "mixed_precision": bool(mixed_precision_enabled),
        "num_parallel_calls": int(args.num_parallel_calls),
        "prefetch_batches": int(args.prefetch_batches),
        "learning_rate": float(args.learning_rate),
        "weight_decay": args.weight_decay,
        "gradient_clip_norm": args.gradient_clip_norm,
        "early_stopping_patience": int(args.early_stopping_patience),
        "scheduler": args.scheduler,
        "reduce_lr_patience": int(args.reduce_lr_patience),
        "reduce_lr_factor": float(args.reduce_lr_factor),
        "min_lr": float(args.min_lr),
        "hidden_channels": args.hidden_channels,
        "num_convlstm_layers": args.num_convlstm_layers,
        "random_seed": args.random_seed,
        "max_train_windows": args.max_train_windows,
        "max_val_windows": args.max_val_windows,
    }
    manifest_path = os.path.join(args.out_dir, "train_manifest.json")
    with open(manifest_path, "w") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"[manifest] saved -> {manifest_path}")


def main():
    _enable_tf_gpu_memory_growth()

    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["seq2seq", "encdec", "autoregressive"], default="seq2seq")
    parser.add_argument("--forcing_dir", type=str, default=DEFAULT_FORCING_DIR)
    parser.add_argument("--et", type=str, default=DEFAULT_ET_FILE)
    parser.add_argument("--sm", type=str, default=DEFAULT_SM_FILE)
    parser.add_argument("--years", type=str, default="2015,2016,2017,2018,2019")
    parser.add_argument("--out_dir", type=str, default=".")
    parser.add_argument("--seq_len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--split_date", type=str, default="2019-01-01")
    parser.add_argument("--targets", type=str, default="ET,SM")
    parser.add_argument("--use_sm_feature", type=int, default=0)
    parser.add_argument("--mixed_precision", type=str, default="auto", choices=["auto", "on", "off", "1", "0"])
    parser.add_argument("--num_parallel_calls", type=int, default=1)
    parser.add_argument("--prefetch_batches", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1.0e-3)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--gradient_clip_norm", type=float, default=None)
    parser.add_argument("--early_stopping_patience", type=int, default=10)
    parser.add_argument("--scheduler", type=str, default="reduce_on_plateau", choices=["reduce_on_plateau", "none"])
    parser.add_argument("--reduce_lr_patience", type=int, default=5)
    parser.add_argument("--reduce_lr_factor", type=float, default=0.5)
    parser.add_argument("--min_lr", type=float, default=1.0e-6)
    parser.add_argument("--hidden_channels", type=str, default=None)
    parser.add_argument("--num_convlstm_layers", type=int, default=None)
    parser.add_argument("--random_seed", type=int, default=None)
    parser.add_argument("--max_train_windows", type=int, default=None)
    parser.add_argument("--max_val_windows", type=int, default=None)
    args = parser.parse_args()

    _set_random_seed(args.random_seed)
    years = [int(x) for x in args.years.split(",") if x.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    mixed_precision_enabled = _configure_mixed_precision(args.mixed_precision)
    _write_train_manifest(args, years, mixed_precision_enabled)

    print(f"[arch] {args.arch}")
    print("[0] Reading ELM bounds...")
    elm_latmin, elm_latmax, elm_lonmin, elm_lonmax = _elm_bounds_from_targets(args.et, args.sm)
    print(f" ELM lat: {elm_latmin:.6f} .. {elm_latmax:.6f}")
    print(f" ELM lon: {elm_lonmin:.6f} .. {elm_lonmax:.6f} (degrees_east)")

    sample_forcing = os.path.join(args.forcing_dir, f"clmforc.nldas.{years[0]}.nc")
    print("[1] Computing NLDAS crop slices using LATIXY/LONGXY...")
    lat_slice, lon_slice = _compute_nldas_crop_slices(sample_forcing, elm_latmin, elm_latmax, elm_lonmin, elm_lonmax, pad_cells=1)
    print(f" lat_slice={lat_slice}, lon_slice={lon_slice}")

    print("[2] Loading cropped NLDAS forcing into a single array...")
    x_base, forcing_days, lat2d, lon2d = load_nldas_forcing_array(args.forcing_dir, years, lat_slice, lon_slice)
    print(f" forcing array: {x_base.shape}")
    print(f" cropped grid: H={lat2d.shape[0]}, W={lat2d.shape[1]}")
    print(f" cropped bounds lat {lat2d.min():.4f}..{lat2d.max():.4f} lon {lon2d.min():.4f}..{lon2d.max():.4f}")

    print("[3] Loading ELM ET/SM...")
    et_da, sm_da = load_elm_targets(args.et, args.sm)
    et_days = _to_day_key(et_da.time.values)
    sm_days = _to_day_key(sm_da.time.values)

    common_days = np.intersect1d(np.intersect1d(forcing_days, et_days), sm_days)
    if common_days.size == 0:
        raise RuntimeError("No overlapping daily dates between forcing and ELM targets.")

    x_base = x_base[np.isin(forcing_days, common_days)]
    et_da = et_da.isel(time=np.isin(et_days, common_days))
    sm_da = sm_da.isel(time=np.isin(sm_days, common_days))
    common_days = np.sort(common_days)
    print(f" common days: {common_days.size} ({common_days[0]} .. {common_days[-1]})")

    print("[4] Regridding ELM targets onto cropped NLDAS grid...")
    lat_src = et_da["lat"].values
    lon_src = et_da["lon"].values
    y_et = _bilinear_regrid_3d(np.asarray(et_da.values, dtype=np.float32), lat_src, lon_src, lat2d, lon2d)
    y_sm = _bilinear_regrid_3d(np.asarray(sm_da.values, dtype=np.float32), lat_src, lon_src, lat2d, lon2d)
    del et_da
    del sm_da
    gc.collect()

    print("[5] Computing feature statistics...")
    print(f" X_base: {x_base.shape}  y_et: {y_et.shape}  y_sm: {y_sm.shape}")
    split_day = np.datetime64(args.split_date, "D")
    split_idx = int(np.searchsorted(common_days, split_day))
    split_idx = max(1, min(split_idx, common_days.size - 1))
    min_split = args.seq_len + args.horizon
    if split_idx < min_split:
        split_idx = min_split
    if split_idx >= common_days.size:
        split_idx = common_days.size - 1
    print(f" split_date={split_day} -> split_idx={split_idx}")

    base_mu, base_sd = compute_feature_stats(x_base, split_idx)
    train_kwargs = {
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "gradient_clip_norm": args.gradient_clip_norm,
        "early_stopping_patience": args.early_stopping_patience,
        "scheduler": args.scheduler,
        "reduce_lr_patience": args.reduce_lr_patience,
        "reduce_lr_factor": args.reduce_lr_factor,
        "min_lr": args.min_lr,
        "hidden_channels": args.hidden_channels,
        "num_convlstm_layers": args.num_convlstm_layers,
        "max_train_windows": args.max_train_windows,
        "max_val_windows": args.max_val_windows,
        "random_seed": args.random_seed,
    }

    targets = [t.strip().upper() for t in args.targets.split(",") if t.strip()]
    need_sm_for_et = ("ET" in targets) and int(args.use_sm_feature) == 1
    do_sm = ("SM" in targets) or need_sm_for_et

    sm_best_path = None
    sm_y_mu = None
    sm_y_sd = None

    if do_sm:
        print("[6] Training SM model first...")
        sm_best_path, sm_y_mu, sm_y_sd = train_one_target(
            "SM",
            args.arch,
            x_base,
            base_mu,
            base_sd,
            y_sm,
            split_idx,
            args.out_dir,
            args.seq_len,
            args.horizon,
            args.epochs,
            args.batch_size,
            base_mu,
            base_sd,
            extra_feature=None,
            num_parallel_calls=args.num_parallel_calls,
            prefetch_batches=args.prefetch_batches,
            **train_kwargs,
        )

    if "ET" in targets:
        if int(args.use_sm_feature) == 1:
            if sm_best_path is None:
                raise RuntimeError("SM model path missing but use_sm_feature=1.")
            print("[7] Building SM-predicted feature series for ET...")
            sm_pred_phys = build_pred_series_from_best_model(
                sm_best_path,
                x_base,
                base_mu,
                base_sd,
                args.seq_len,
                args.horizon,
                args.batch_size,
                sm_y_mu,
                sm_y_sd,
            )

            first_t = args.seq_len + args.horizon - 1
            sm_feat_mu, sm_feat_sd = compute_extra_feature_stats(sm_pred_phys, first_t, split_idx)
            sm_fill_value = float(sm_feat_mu.reshape(-1)[0])
            sm_pred_filled = np.nan_to_num(sm_pred_phys, nan=sm_fill_value, posinf=sm_fill_value, neginf=sm_fill_value).astype(np.float32)
            sm_pred_filled[:first_t] = sm_fill_value

            et_mu = np.concatenate([base_mu, sm_feat_mu], axis=-1)
            et_sd = np.concatenate([base_sd, sm_feat_sd], axis=-1)

            print("[8] Training ET model with extra SM feature channel...")
            train_one_target(
                "ET",
                args.arch,
                x_base,
                et_mu,
                et_sd,
                y_et,
                split_idx,
                args.out_dir,
                args.seq_len,
                args.horizon,
                args.epochs,
                args.batch_size,
                et_mu,
                et_sd,
                extra_feature=sm_pred_filled,
                num_parallel_calls=args.num_parallel_calls,
                prefetch_batches=args.prefetch_batches,
                **train_kwargs,
            )
        else:
            print("[7] Training ET model (no SM feature)...")
            train_one_target(
                "ET",
                args.arch,
                x_base,
                base_mu,
                base_sd,
                y_et,
                split_idx,
                args.out_dir,
                args.seq_len,
                args.horizon,
                args.epochs,
                args.batch_size,
                base_mu,
                base_sd,
                extra_feature=None,
                num_parallel_calls=args.num_parallel_calls,
                prefetch_batches=args.prefetch_batches,
                **train_kwargs,
            )

    print("\nDONE.")


if __name__ == "__main__":
    main()
