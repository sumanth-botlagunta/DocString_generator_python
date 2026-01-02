import os
import torch
from typing import Tuple
from transformers import (
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig,
)
from peft import get_peft_model, TaskType, LoraConfig, prepare_model_for_kbit_training
from src.data_loader import DataLoader


class ModelTrainer:

    def __init__(self, config_path: str = "../configs/default_config.yaml"):
        self.data_loader = DataLoader(config_path)
        self.config = self.data_loader.config
        self.tokenizer = self.data_loader.tokenizer
        self.model = None
        self.trainer = None
        self.train_dataset = None
        self.val_dataset = None

    def load_datasets(self) -> Tuple:
        self.train_dataset, self.val_dataset = self.data_loader.get_data_loaders()
        return self.train_dataset, self.val_dataset

    def load_model(self) -> None:
        model_name = self.config["model"]["name"]
        lora_config_data = self.config.get("lora", {})
        use_qlora = lora_config_data.get("use_qlora", False)

        if use_qlora and not torch.cuda.is_available():
            print("⚠️  WARNING: QLoRA (4-bit) requires an NVIDIA GPU (CUDA).")
            print("⚠️  Detected non-CUDA environment. Disabling QLoRA and falling back to Standard LoRA.")
            use_qlora = False

        if use_qlora:
            print("⚡ QLoRA Enabled: Loading model in 4-bit precision...")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_storage="uint8",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=False,
            )
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name, quantization_config=bnb_config, device_map="auto"
            )
            self.model = prepare_model_for_kbit_training(self.model)
        else:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        if lora_config_data.get("use_lora", False):
            peft_config = LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM,
                inference_mode=False,
                r=lora_config_data["r"],
                lora_alpha=lora_config_data["alpha"],
                lora_dropout=lora_config_data["dropout"],
                target_modules=["q", "v"],
            )
            self.model = get_peft_model(self.model, peft_config)
            self.model.print_trainable_parameters()

    def create_training_arguments(self) -> Seq2SeqTrainingArguments:
        train_samples = self.config["data"]["train_samples"]
        batch_size = self.config["training"]["batch_size"]
        num_epochs = self.config["training"]["epochs"]
        max_steps = (train_samples // batch_size) * num_epochs

        training_args = Seq2SeqTrainingArguments(
            output_dir=self.config["model"]["model_dir"],
            eval_strategy="steps",
            eval_steps=self.config["training"]["logging_steps"],
            logging_steps=self.config["training"]["logging_steps"],
            learning_rate=float(self.config["training"]["learning_rate"]),
            per_device_train_batch_size=self.config["training"]["batch_size"],
            per_device_eval_batch_size=self.config["training"]["batch_size"],
            weight_decay=self.config["training"]["weight_decay"],
            save_total_limit=self.config["training"]["save_limit"],
            num_train_epochs=1,
            warmup_steps=self.config["training"]["warmup_steps"],
            predict_with_generate=True,
            fp16=self.config["training"]["fp16"],
            push_to_hub=False,
            report_to="wandb",
            run_name=self.config["project"]["name"],
            max_steps=max_steps,
        )
        return training_args

    def build_trainer(self) -> Seq2SeqTrainer:
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        if self.train_dataset is None or self.val_dataset is None:
            raise ValueError("Datasets not loaded. Call load_datasets() first.")

        training_args = self.create_training_arguments()

        self.trainer = Seq2SeqTrainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.val_dataset,
            tokenizer=self.tokenizer,
            data_collator=DataCollatorForSeq2Seq(tokenizer=self.tokenizer, model=self.model),
        )
        return self.trainer

    def train(self) -> None:
        if self.trainer is None:
            raise ValueError("Trainer not built. Call build_trainer() first.")
        self.trainer.train()

    def save_model(self, save_path: str = None) -> None:
        if self.trainer is None:
            raise ValueError("Trainer not built. Call build_trainer() first.")

        if save_path is None:
            save_path = os.path.join(self.config["model"]["model_dir"], "final_model")

        self.trainer.save_model(save_path)
        self.tokenizer.save_pretrained(save_path)
        print(f"Model saved to {save_path}")
