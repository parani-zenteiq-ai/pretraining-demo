from transformers import LlamaConfig

# 1.5B parameter Llama-style model configuration
model_config = LlamaConfig(
    vocab_size=32000,           
    hidden_size=2048,            
    intermediate_size=8192,      # Increased from 5504 (4x hidden_size)
    num_hidden_layers=28,        # Increased from 24
    num_attention_heads=16,      
    num_key_value_heads=16,      
    max_position_embeddings=2048,
    rms_norm_eps=1e-5,
    tie_word_embeddings=False,
    rope_theta=10000.0,
    attention_dropout=0.0,
    use_cache=False,
)
print("✅ Model configuration created successfully.")

# Verify parameter count
def count_parameters(config):
    # Rough estimation
    vocab = config.vocab_size
    hidden = config.hidden_size
    layers = config.num_hidden_layers
    intermediate = config.intermediate_size
    
    # Embeddings
    embed_params = vocab * hidden
    
    # Per layer: attention + FFN
    per_layer = (
        4 * hidden * hidden +  # QKV + output projection
        2 * hidden * intermediate  # FFN up + down
    )
    
    total = embed_params + (layers * per_layer) + (vocab * hidden)  # + output layer
    return total / 1e9  # Convert to billions

print(f"📊 Model Configuration:")
print(f"   Parameters: ~{count_parameters(model_config):.2f}B")
print(f"   Layers: {model_config.num_hidden_layers}")
print(f"   Hidden size: {model_config.hidden_size}")
print(f"   Context length: {model_config.max_position_embeddings}")