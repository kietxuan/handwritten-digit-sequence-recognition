"""Check TensorFlow GPU placement without loading data or starting training."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.gpu_runtime import configure_gpu

if __name__ == '__main__':
    configure_gpu()
    print('GPU check passed. No model was trained.')
