"""Run an existing experiment notebook on GPU without a Jupyter interface."""
import argparse
import json
import os
from pathlib import Path
import sys

NAMES = ['cnn_bigru_attention.ipynb', 'cnn_bilstm_attention.ipynb',
         'cnn_lstm_attention.ipynb', 'crnn_architecture_comparison.ipynb']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook', choices=NAMES, default=NAMES[0])
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--float32', action='store_true', help='Disable mixed precision')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('epochs and batch-size must be positive')
    root = Path(__file__).resolve().parents[1]
    os.environ['PRJ3_EPOCHS'] = str(args.epochs)
    os.environ['PRJ3_BATCH_SIZE'] = str(args.batch_size)
    os.environ['PRJ3_MIXED_PRECISION'] = '0' if args.float32 else '1'
    os.chdir(root / 'notebooks')
    sys.path.insert(0, str(root))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **kw: plt.close('all')
    notebook = json.loads((root / 'notebooks' / args.notebook).read_text(encoding='utf-8'))
    namespace = {'__name__': '__main__', 'display': print}
    for index, cell in enumerate(notebook['cells']):
        if cell['cell_type'] == 'code':
            exec(compile(''.join(cell['source']), f'{args.notebook} cell {index}', 'exec'), namespace)


if __name__ == '__main__':
    main()
