"""GPU setup and reproducible output handling for the existing Prj3 notebooks."""
from datetime import datetime, timezone
from pathlib import Path
import json
import platform
import os
import sys
import warnings

import numpy as np
import pandas as pd

_DLL_HANDLES = []
if os.name == 'nt':
    cuda_dlls = Path(sys.prefix) / 'Library' / 'bin'
    if cuda_dlls.is_dir():
        os.environ['PATH'] = str(cuda_dlls) + os.pathsep + os.environ.get('PATH', '')
        _DLL_HANDLES.append(os.add_dll_directory(str(cuda_dlls)))


def configure_gpu(*, mixed_precision=True, seed=42, require_gpu=True):
    import tensorflow as tf
    import keras

    devices = tf.config.list_physical_devices('GPU')
    if not devices and require_gpu:
        raise RuntimeError(
            'TensorFlow cannot see a GPU. On native Windows, select the '
            'Prj3 TF 2.10 GPU kernel or use scripts/Start-TF210.ps1. '
            'The original Python 3.11 .venv cannot run TensorFlow 2.10 GPU. '
            'See docs/GPU_RUN.md.'
        )
    try:
        for device in devices:
            tf.config.experimental.set_memory_growth(device, True)
    except RuntimeError as error:
        raise RuntimeError('Restart the notebook kernel and run GPU setup before model creation.') from error
    tf.keras.utils.set_random_seed(seed)
    policy = 'mixed_float16' if mixed_precision and devices else 'float32'
    keras.mixed_precision.set_global_policy(policy)
    # A real operation checks placement rather than relying on nvidia-smi alone.
    with tf.device('/GPU:0' if devices else '/CPU:0'):
        probe = tf.matmul(tf.ones((16, 16)), tf.ones((16, 16)))
    if require_gpu and 'GPU:' not in probe.device.upper():
        raise RuntimeError(f'The GPU probe ran on {probe.device}. GPU execution is unavailable.')
    details = [tf.config.experimental.get_device_details(device) for device in devices]
    info = {
        'tensorflow_version': tf.__version__,
        'keras_version': keras.__version__,
        'python_version': platform.python_version(),
        'gpu_names': [item.get('device_name', device.name) for item, device in zip(details, devices)],
        'probe_device': probe.device,
        'precision_policy': policy,
        'seed': seed,
    }
    print(json.dumps(info, indent=2))
    return info


def load_reference_labels(dataset_dir, n_images):
    """Prefer CSV strings so leading zeroes are retained, checking cache alignment."""
    dataset_dir = Path(dataset_dir)
    cached = np.load(dataset_dir / 'labels.npy')
    csv_path = dataset_dir / 'labels.csv'
    if csv_path.exists():
        labels = pd.read_csv(csv_path, dtype={'label': str})['label'].astype(str).to_numpy()
        if len(labels) != n_images or len(cached) != n_images:
            raise ValueError('Image cache, label cache and labels.csv must have the same number of rows.')
        if not all(label.isascii() and label.isdigit() and 1 <= len(label) <= 8 for label in labels):
            raise ValueError('Expected labels containing one to eight ASCII digits.')
        if not np.array_equal(np.array([int(label) for label in labels]), cached.astype(np.int64)):
            raise ValueError('labels.csv does not match labels.npy row order. Rebuild the caches.')
        return labels, 'labels.csv strings, checked against labels.npy'
    if len(cached) != n_images:
        raise ValueError('The number of cached labels does not match the images.')
    warnings.warn('labels.csv is missing. Any leading zeroes lost in labels.npy cannot be recovered.')
    return cached.astype(str), 'labels.npy strings; original leading zeroes unavailable'


def create_run(root, experiment, version, settings):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory = Path(root) / 'output' / experiment / 'runs' / stamp
    directory.mkdir(parents=True, exist_ok=False)
    info = dict(settings, experiment=experiment, version=version, started_at_utc=stamp)
    (directory / 'config.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print('This run saves to', directory)
    return directory


def make_dataset(images, decoder_inputs, targets, pad_token, batch_size, *, shuffle=False, seed=42):
    import tensorflow as tf
    # Keep full data arrays on the host. Only batches are transferred to the GPU.
    weights = (targets != pad_token).astype(np.float32)
    with tf.device('/CPU:0'):
        dataset = tf.data.Dataset.from_tensor_slices((
            (np.asarray(images, dtype=np.float32), decoder_inputs.astype(np.int32)),
            targets.astype(np.int32), weights,
        ))
        if shuffle:
            dataset = dataset.shuffle(min(len(images), 1024), seed=seed, reshuffle_each_iteration=True)
        dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset


def autoregressive_predict(model, images, max_output_length, pad_token, start_token, end_token, *, batch_size=64):
    """Decode bounded batches and retain the final generated token, including END."""
    import tensorflow as tf

    @tf.function(reduce_retracing=True)
    def forward(image_batch, decoder_batch):
        return model([image_batch, decoder_batch], training=False)

    strings, ended = [], []
    for offset in range(0, len(images), batch_size):
        batch = np.asarray(images[offset:offset + batch_size], dtype=np.float32)
        decoder = np.full((len(batch), max_output_length), pad_token, dtype=np.int32)
        decoder[:, 0] = start_token
        generated = np.full_like(decoder, pad_token)
        finished = np.zeros(len(batch), dtype=bool)
        for step in range(max_output_length):
            probabilities = forward(batch, decoder).numpy()[:, step, :].copy()
            probabilities[:, [pad_token, start_token]] = -np.inf
            next_tokens = probabilities.argmax(axis=-1).astype(np.int32)
            next_tokens[finished] = end_token
            generated[:, step] = next_tokens
            finished |= next_tokens == end_token
            if step + 1 < max_output_length:
                decoder[:, step + 1] = next_tokens
            if finished.all():
                break
        for row, has_end in zip(generated, finished):
            digits = []
            for token in row:
                if token == end_token or token == pad_token:
                    break
                digits.append(str(int(token)))
            strings.append(''.join(digits))
            ended.append(bool(has_end))
        print(f'Decoded {min(offset + len(batch), len(images))}/{len(images)} images', end='\r')
    print()
    return np.array(strings, dtype=str), np.array(ended, dtype=bool)


def edit_distance(reference, predicted):
    previous = list(range(len(predicted) + 1))
    for index, character in enumerate(reference, 1):
        current = [index]
        for column, other in enumerate(predicted, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (character != other)))
        previous = current
    return previous[-1]


def evaluate_sequences(reference, predicted, ended=None):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    reference, predicted = np.asarray(reference, dtype=str), np.asarray(predicted, dtype=str)
    if len(reference) != len(predicted) or not len(reference):
        raise ValueError('Expected nonempty reference and prediction arrays with equal lengths.')
    true_numbers = np.array([float(text) for text in reference], dtype=np.float64)
    predicted_numbers = np.array([float(text) if text else 0.0 for text in predicted], dtype=np.float64)
    total_characters = sum(map(len, reference))
    r2 = float(r2_score(true_numbers, predicted_numbers))
    metrics = {
        'Sequence_Accuracy': float(np.mean(reference == predicted)),
        'Numeric_Match_Accuracy': float(np.mean(true_numbers == predicted_numbers)),
        'CER': sum(edit_distance(a, b) for a, b in zip(reference, predicted)) / total_characters,
        'MAE': float(mean_absolute_error(true_numbers, predicted_numbers)),
        'RMSE': float(np.sqrt(mean_squared_error(true_numbers, predicted_numbers))),
        'R2': r2, 'NSE': r2,
    }
    if ended is not None:
        metrics['End_Token_Rate'] = float(np.mean(ended))
    return metrics


def save_run(directory, model, history, reference, predictions, ended, metrics, metadata):
    directory = Path(directory)
    checkpoint = directory / 'best.keras'
    if not checkpoint.exists():
        model.save(checkpoint)
    pd.DataFrame(history.history).to_csv(directory / 'history_summary.csv', index_label='epoch_zero_based')
    pd.DataFrame({
        'reference': np.asarray(reference, dtype=str),
        'prediction': predictions,
        'correct': np.asarray(reference, dtype=str) == predictions,
        'generated_end_token': ended,
    }).to_csv(directory / 'predictions.csv', index=False)
    report = dict(metadata, **metrics,
                  Evaluation='exact_string_and_numeric_v2',
                  Epochs_Run=len(history.history['loss']),
                  Best_Epoch=int(np.argmin(history.history['val_loss'])) + 1,
                  Parameters=model.count_params())
    pd.DataFrame([report]).to_csv(directory / 'results.csv', index=False)
    (directory / 'results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Saved checkpoint, history, predictions and metrics to', directory)
