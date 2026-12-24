"""Exercise all six existing architectures on synthetic data, without a full training run."""
from pathlib import Path
import sys
import tempfile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.gpu_runtime import configure_gpu, make_dataset, autoregressive_predict, evaluate_sequences, save_run


def main():
    info = configure_gpu()
    import keras
    from models.cnn_bigru_attention import build_cnn_bigru_attention
    from models.cnn_bilstm_attention import build_cnn_bilstm_attention
    from models.cnn_lstm_attention import build_cnn_lstm_attention
    from models.crnn_architecture_comparison import build_model_1, build_model_2, build_model_3
    factories = [
        (build_cnn_bigru_attention, ((28, 224, 1), 9, 13)),
        (build_cnn_bilstm_attention, ((28, 224, 1), 9, 13)),
        (build_cnn_lstm_attention, ((28, 224, 1), 9, 13)),
        (build_model_1, ((28, 224, 1), 13, 9)),
        (build_model_2, ((28, 224, 1), 13, 9)),
        (build_model_3, ((28, 224, 1), 13, 9)),
    ]
    images = np.random.default_rng(42).random((4, 28, 224, 1), dtype=np.float32)
    decoder = np.full((4, 9), 10, np.int32)
    targets = np.full_like(decoder, 10)
    decoder[:, :3] = [11, 1, 2]
    targets[:, :3] = [1, 2, 12]
    reference = np.array(['12'] * 4)
    for index, (factory, args) in enumerate(factories):
        keras.backend.clear_session()
        keras.mixed_precision.set_global_policy('mixed_float16')
        model = factory(*args)
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss='sparse_categorical_crossentropy',
                      weighted_metrics=['sparse_categorical_accuracy'], jit_compile=False)
        dataset = make_dataset(images, decoder, targets, 10, 2)
        history = model.fit(dataset, validation_data=dataset, epochs=1, verbose=0)
        assert np.isfinite(history.history['loss']).all()
        probabilities = model([images[:2], decoder[:2]], training=False).numpy()
        assert probabilities.dtype == np.float32
        np.testing.assert_allclose(probabilities.sum(-1), 1, atol=1e-5)
        if index == 0:
            predictions, ended = autoregressive_predict(model, images, 9, 10, 11, 12, batch_size=2)
            metrics = evaluate_sequences(reference, predictions, ended)
            with tempfile.TemporaryDirectory() as directory:
                save_run(directory, model, history, reference, predictions, ended, metrics,
                         {'purpose': 'synthetic_smoke_test', **info})
                reloaded = keras.models.load_model(Path(directory) / 'best.keras', compile=False)
                np.testing.assert_allclose(reloaded([images[:2], decoder[:2]], training=False).numpy(), probabilities, atol=1e-5)
        print('GPU SYNTHETIC CHECK PASSED', factory.__name__, flush=True)
    print('All six models passed. No dataset benchmark was run.')


if __name__ == '__main__':
    main()
