from transformers import AutoConfig

model_id = "Oriserve/Whisper-Hindi2Hinglish-Apex"
config = AutoConfig.from_pretrained(model_id)
print(f"Hidden size: {config.d_model}")
