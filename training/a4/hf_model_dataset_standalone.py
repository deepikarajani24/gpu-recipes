# python3 -m venv gcs_test_env
# source gcs_test_env/bin/activate
# pip install datasets transformers accelerate huggingface_hub

'''
This script can be run locally. It tests the compatibility of a large Hugging Face model and dataset by streaming data from the dataset and tokenizing it using the model's tokenizer.
It does not do training. 
'''
import time
from datasets import load_dataset
from transformers import AutoTokenizer
from huggingface_hub import login

# 1. SETUP
# Replace with your actual HF Token
HF_TOKEN = <add-hf-token-here> 

# Target Artifacts
DATASET_ID = "EleutherAI/the_pile_deduplicated"
MODEL_ID = "meta-llama/Llama-3.1-70B-Instruct"

print("--- STARTING SMOKE TEST ---")

# 2. AUTHENTICATE
# Llama 3.1 is a gated model. You must login.
try:
    login(token=HF_TOKEN)
    print("✔ Authentication successful.")
except Exception as e:
    print(f"❌ Authentication Failed: {e}")
    exit()

# 3. TEST DATASET STREAMING
# We use streaming=True to simulate the GCSFS workload (no local download)
try:
    print(f"Attempting to stream {DATASET_ID}...")
    # The Pile is huge, so we only fetch the first few rows
    ds = load_dataset(DATASET_ID, split="train", streaming=True)
    
    start_time = time.time()
    sample = next(iter(ds))
    duration = time.time() - start_time
    
    print(f"✔ Dataset stream works (Latency: {duration:.4f}s)")
    print(f"✔ Column names found: {list(sample.keys())}")
    
    # Critical Check: Does it have a 'text' column?
    if 'text' not in sample:
        print("❌ CRITICAL FAIL: Dataset missing 'text' column.")
        exit()
        
except Exception as e:
    print(f"❌ Dataset Load Failed: {e}")
    print("Note: This often fails if the machine has no internet or strict firewall.")
    exit()

# 4. TEST TOKENIZER COMPATIBILITY
# We load ONLY the tokenizer. Loading the full 70B model requires ~140GB VRAM.
try:
    print(f"Loading tokenizer for {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    
    # Test on the actual data sample
    text_input = sample['text'][:500] # Take first 500 chars
    tokens = tokenizer(text_input, return_tensors="pt")
    
    print(f"✔ Tokenizer loaded successfully.")
    print(f"✔ Sample tokenization shape: {tokens['input_ids'].shape}")
    print("--- TEST PASSED: Dataset and Model are compatible ---")

except OSError as e:
    print(f"❌ Model Access Failed: {e}")
    print("Did you accept the license on the Hugging Face model page?")
except Exception as e:
    print(f"❌ Tokenization Failed: {e}")