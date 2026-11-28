
from pathlib import Path
import importlib
import sys

import torch


class KronosModel:
    def __init__(
        self,
        source_path,
        model_path=None,
        tokenizer_path=None,
        device='auto'
    ):
        self.base_path = Path(__file__).resolve().parent

        self.model_path = Path(model_path) if model_path else (
            self.base_path / 'model' / 'kronos'
        )

        self.tokenizer_path = Path(tokenizer_path) if tokenizer_path else (
            self.base_path / 'model' / 'kronos-tokenizer'
        )

        self.source_path = Path(source_path).resolve()

        if device == 'auto':
            self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        self.model = None
        self.tokenizer = None
        self.kronos_module = None

        self.load_model()

    def load_model(self):
        if not self.source_path.is_dir():
            raise FileNotFoundError(
                f'Kronos source not found: {self.source_path}'
            )

        if not self.model_path.is_dir():
            raise FileNotFoundError(
                f'Model directory not found: {self.model_path}'
            )

        if not self.tokenizer_path.is_dir():
            raise FileNotFoundError(
                f'Tokenizer directory not found: {self.tokenizer_path}'
            )

        if str(self.source_path) not in sys.path:
            sys.path.insert(0, str(self.source_path))

        self.kronos_module = importlib.import_module('model')

        self.model = self.kronos_module.Kronos.from_pretrained(
            str(self.model_path)
        )

        self.tokenizer = self.kronos_module.KronosTokenizer.from_pretrained(
            str(self.tokenizer_path)
        )

        self.model.eval()
        self.tokenizer.eval()

        return self.model, self.tokenizer

    def get_status(self):
        return {
            'loaded': self.model is not None and self.tokenizer is not None,
            'device': self.device,
            'model_path': str(self.model_path),
            'tokenizer_path': str(self.tokenizer_path)
        }

    def unload_model(self):
        self.model = None
        self.tokenizer = None
        self.kronos_module = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


