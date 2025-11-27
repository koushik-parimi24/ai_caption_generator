from transformers import AutoConfig

model_id = "Oriserve/Whisper-Hindi2Hinglish-Apex"
config = AutoConfig.from_pretrained(model_id)
print(f"Num hidden layers: {config.encoder_layers} (encoder), {config.decoder_layers} (decoder)")
