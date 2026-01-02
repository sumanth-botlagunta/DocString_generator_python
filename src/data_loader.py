import yaml
import os
from pathlib import Path
from typing import Dict, Tuple, Any
from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer


class DataLoader:

    def __init__(self, config_path: str = "../configs/default_config.yaml"):
        self.config = self._load_config(config_path)
        self.tokenizer = self._load_tokenizer()
        self.dataset = None
        self.train_data = None
        self.val_data = None

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        # Resolve config path - handle both relative and absolute paths
        config_file = Path(config_path)
        
        # If relative path doesn't exist, try relative to project root
        if not config_file.exists():
            project_root = Path(__file__).parent.parent
            config_file = project_root / config_path.lstrip("../")
        
        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
            
        with open(config_file, "r") as f:
            config = yaml.safe_load(f)
        return config

    def _load_tokenizer(self) -> AutoTokenizer:
        model_name = self.config["model"]["name"]
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        return tokenizer

    def load_dataset(self, split: str = "train", streaming: bool = True):
        self.dataset = load_dataset(
            self.config["data"]["dataset_name"],
            self.config["data"]["subset"],
            split=split,
            streaming=streaming,
        )
        return self.dataset

    def shuffle_dataset(self, seed: int = 42) -> None:
        if self.dataset is None:
            raise ValueError("Dataset not loaded. Call load_dataset() first.")

        self.dataset = self.dataset.shuffle(
            seed=seed, buffer_size=self.config["data"]["buffer_size"]
        )

    def split_dataset(self) -> Tuple:
        if self.dataset is None:
            raise ValueError("Dataset not loaded. Call load_dataset() first.")

        val_size = self.config["data"]["val_samples"]
        train_size = self.config["data"]["train_samples"]

        self.val_data = self.dataset.take(val_size)
        self.train_data = self.dataset.skip(val_size).take(train_size)

        return self.train_data, self.val_data

    def preprocess_function(self, examples: Dict) -> Dict:
        input_col = self.config["data"]["input_column"]
        target_col = self.config["data"]["target_column"]

        inputs = [f"summarize: {code}" for code in examples[input_col]]
        targets = [doc for doc in examples[target_col]]

        model_inputs = self.tokenizer(
            inputs,
            max_length=self.config["model"]["max_input_length"],
            padding="max_length",
            truncation=True,
        )

        labels = self.tokenizer(
            targets,
            max_length=self.config["model"]["max_target_length"],
            padding="max_length",
            truncation=True,
        )

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    def prepare_datasets(self) -> Tuple:
        if self.train_data is None or self.val_data is None:
            raise ValueError("Datasets not split. Call split_dataset() first.")

        self.train_data = self.train_data.map(
            self.preprocess_function, batched=True
        )
        self.val_data = self.val_data.map(self.preprocess_function, batched=True)

        return self.train_data, self.val_data

    def get_data_loaders(self) -> Tuple:
        self.load_dataset()
        self.shuffle_dataset()
        self.split_dataset()
        self.prepare_datasets()

        return self.train_data, self.val_data

    def get_dataset_info(self) -> Dict[str, Any]:
        if self.dataset is None:
            raise ValueError("Dataset not loaded. Call load_dataset() first.")

        info = {
            "dataset_name": self.config["data"]["dataset_name"],
            "subset": self.config["data"]["subset"],
            "input_column": self.config["data"]["input_column"],
            "target_column": self.config["data"]["target_column"],
        }

        try:
            info["dataset_size"] = self.dataset.dataset_size
        except AttributeError:
            info["dataset_size"] = "Unknown (streaming mode)"

        return info
