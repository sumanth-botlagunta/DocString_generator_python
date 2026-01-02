# Docstring AI

![Docstring Generator Banner](assets/banner.png)

Automated Python docstring generator using CodeT5 with LoRA/QLoRA fine-tuning.

## Setup

```bash
conda create -n docstring_ai python=3.10
conda activate docstring_ai
pip install -r requirements.txt
```

## Training

```bash
python scripts/train.py
```

## Inference

```bash
python scripts/inference.py --model-path ./checkpoints/final_model --code "def hello(name): print(f'Hello {name}')"
```

## Configuration

Edit `configs/default_config.yaml` to customize model, data, and training parameters.

## References

- [Transformers Library](https://github.com/huggingface/transformers)
- [CodeT5: Identifier-aware Unified Pre-trained Encoder-Decoder Models for Code Understanding and Generation](https://arxiv.org/abs/2109.00859)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [CodeSearchNet Dataset](https://github.com/github/CodeSearchNet)
- [Hugging Face Datasets](https://huggingface.co/datasets)
- [PEFT (Parameter-Efficient Fine-Tuning)](https://github.com/huggingface/peft)

## Project Structure

```
src/
  ├── data_loader.py      # Dataset loading and preprocessing
  └── trainer.py          # Model training class
scripts/
  ├── train.py            # Training script
  └── inference.py        # Inference script
configs/
  └── default_config.yaml # Configuration
notebooks/               # Jupyter notebooks for exploration
```
