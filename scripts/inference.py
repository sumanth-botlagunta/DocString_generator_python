import sys
import os
import argparse
import torch
from pathlib import Path
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from peft import PeftModel, PeftConfig


class DeviceManager:
    @staticmethod
    def get_device():
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"


class ModelLoader:
    def __init__(self, model_path: str):
        self.model_path = Path(model_path)
        self.device = DeviceManager.get_device()
        self.model = None
        self.tokenizer = None

    def is_lora_model(self) -> bool:
        return (self.model_path / "adapter_config.json").exists()

    def load(self) -> None:
        if self.is_lora_model():
            self._load_lora_model()
        else:
            self._load_standard_model()

    def _load_lora_model(self) -> None:
        config = PeftConfig.from_pretrained(str(self.model_path))
        base_model_name = config.base_model_name_or_path
        
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        base_model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name)
        self.model = PeftModel.from_pretrained(base_model, str(self.model_path))

    def _load_standard_model(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
        self.model = AutoModelForSeq2SeqLM.from_pretrained(str(self.model_path))

    def prepare_for_inference(self) -> None:
        self.model.to(device=self.device)
        self.model.eval()


class DocstringGenerator:
    def __init__(self, model, tokenizer, device: str):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def generate(self, code_snippet: str) -> str:
        inputs = self.tokenizer(
            code_snippet,
            return_tensors="pt",
            truncation=True,
            max_length=256
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=20,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=2
            )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)


class Inferencer:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.loader = ModelLoader(model_path)
        self.generator = None
        self._initialize()

    def _initialize(self) -> None:
        self.loader.load()
        self.loader.prepare_for_inference()
        self.generator = DocstringGenerator(
            self.loader.model,
            self.loader.tokenizer,
            self.loader.device
        )
        print(f"Model loaded from: {self.model_path}")
        print(f"Using device: {self.loader.device}")

    def generate_docstring(self, code_snippet: str) -> str:
        return self.generator.generate(code_snippet)


def main():
    parser = argparse.ArgumentParser(description="Generate docstrings for code snippets")
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to the trained model"
    )
    parser.add_argument(
        "--code",
        type=str,
        help="Code snippet to generate docstring for"
    )
    
    args = parser.parse_args()

    try:
        inferencer = Inferencer(args.model_path)

        if args.code:
            docstring = inferencer.generate_docstring(args.code)
            print("\n" + "=" * 50)
            print("INPUT CODE:")
            print(args.code)
            print("=" * 50)
            print("GENERATED DOCSTRING:")
            print(docstring)
            print("=" * 50)
        else:
            print("Model loaded successfully. Use --code to generate docstrings.")

    except FileNotFoundError as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error during inference: {str(e)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
