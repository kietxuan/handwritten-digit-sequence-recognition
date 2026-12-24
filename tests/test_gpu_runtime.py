"""Regression checks for label preservation, decoding and evaluation."""
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.gpu_runtime import edit_distance, evaluate_sequences, load_reference_labels


class EvaluationTests(unittest.TestCase):
    def test_leading_zeroes_are_part_of_sequence_accuracy(self):
        metrics = evaluate_sequences(['0012', '34'], ['12', '34'])
        self.assertEqual(metrics['Sequence_Accuracy'], 0.5)
        self.assertEqual(metrics['Numeric_Match_Accuracy'], 1.0)
        self.assertAlmostEqual(metrics['CER'], 2 / 6)

    def test_empty_prediction_is_not_a_correct_zero_string(self):
        metrics = evaluate_sequences(['0', '1'], ['', '1'])
        self.assertEqual(metrics['Sequence_Accuracy'], 0.5)
        self.assertEqual(metrics['Numeric_Match_Accuracy'], 1.0)

    def test_edit_distance_counts_insert_delete_and_replace(self):
        self.assertEqual(edit_distance('123', '13'), 1)
        self.assertEqual(edit_distance('12', '102'), 1)
        self.assertEqual(edit_distance('12', '13'), 1)
        self.assertEqual(edit_distance('', '12'), 2)

    def test_csv_strings_preserve_zeroes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.save(root / 'labels.npy', np.array([12, 3]))
            pd.DataFrame({'image': ['0.png', '1.png'], 'label': ['0012', '03']}).to_csv(root / 'labels.csv', index=False)
            labels, source = load_reference_labels(root, 2)
            self.assertEqual(list(labels), ['0012', '03'])
            self.assertIn('labels.csv', source)

    def test_mismatched_label_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.save(root / 'labels.npy', np.array([12, 4]))
            pd.DataFrame({'label': ['12', '03']}).to_csv(root / 'labels.csv', index=False)
            with self.assertRaisesRegex(ValueError, 'row order'):
                load_reference_labels(root, 2)

    def test_unequal_reference_prediction_counts_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_sequences(['12'], ['12', '34'])


class DecoderTests(unittest.TestCase):
    def decode(self, tokens):
        import tensorflow as tf
        from utils.gpu_runtime import autoregressive_predict
        class FixedDecoder:
            def __call__(self, inputs, training=False):
                image_batch, _ = inputs
                probabilities = tf.one_hot(tokens, 13, dtype=tf.float32)[None, :, :]
                return tf.repeat(probabilities, tf.shape(image_batch)[0], axis=0)
        return autoregressive_predict(FixedDecoder(), np.zeros((5, 28, 224, 1), np.float32),
                                      len(tokens), 10, 11, 12, batch_size=2)

    def test_last_generated_token_is_retained(self):
        predictions, ended = self.decode([1, 2, 3])
        self.assertEqual(list(predictions), ['123'] * 5)
        self.assertFalse(ended.any())

    def test_end_token_stops_decoding_and_zero_is_kept(self):
        predictions, ended = self.decode([0, 1, 12, 7])
        self.assertEqual(list(predictions), ['01'] * 5)
        self.assertTrue(ended.all())


if __name__ == '__main__':
    unittest.main()
