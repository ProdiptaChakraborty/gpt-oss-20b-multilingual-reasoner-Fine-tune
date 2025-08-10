# gpt-oss-20b-multilingual-reasoner

This repository contains the notebook and resources used to fine-tune openai/gpt-oss-20b using LoRA (Low-Rank Adaptation) for multilingual reasoning tasks.

Fine-tuning notebook for [`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) with LoRA,  
trained on [HuggingFaceH4/Multilingual-Thinking`](https://huggingface.co/datasets/HuggingFaceH4/Multilingual-Thinking).

**Trained model on Hugging Face:**  
➡ [Prodipta/gpt-oss-20b-multilingual-reasoner](https://huggingface.co/Prodipta/gpt-oss-20b-multilingual-reasoner)

## Quick start
```python
from transformers import pipeline

question = "If you had a time machine, but could only go to the past or the future once and never return, which would you choose and why?"
generator = pipeline("text-generation", model="Prodipta/gpt-oss-20b-multilingual-reasoner", device="cuda")
output = generator([{"role": "user", "content": question}], max_new_tokens=128, return_full_text=False)[0]
print(output["generated_text"])

