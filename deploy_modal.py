import modal
import os
from pydantic import BaseModel

"""
ATLAS Welfare Risk Assessment - Modal Deployment Script
=======================================================

This script deploys the ATLAS-NIST-Measure model to Modal as a serverless 
GPU endpoint. It uses vLLM for high-performance inference and bakes the 
model weights directly into the image to eliminate cold-start download delays.

Optimizations:
- Hardware: A10G (24GB VRAM) for 8B model stability.
- Context: Capped at 8,192 tokens to fit KV cache in VRAM.
- engine: vLLM 0.7.2 + Transformers 4.48.2 (fixes AttributeError).
"""

# --- Configuration ---
# We use the Merged version as it contains full weights required for standalone vLLM.
# Repository: https://huggingface.co/nislam-mics/ATLAS-NIST-Measure-Merged
MODEL_ID = "nislam-mics/ATLAS-NIST-Measure-Merged"
MODEL_DIR = "/model"

def download_model():
    """
    Downloads the full model weights during the Docker image build phase.
    This ensures the model is ready immediately when a container starts.
    """
    from huggingface_hub import snapshot_download
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # download only relevant weights and config
    snapshot_download(
        MODEL_ID, 
        local_dir=MODEL_DIR,
        ignore_patterns=["*.msgpack", "*.h5", "*.bin"], # Prefer safetensors
    )

# --- Container Image Definition ---
vllm_image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "vllm==0.7.2",
        "huggingface_hub",
        "torch",
        "transformers==4.48.2" # Pin to avoid AttributeError in vLLM init
    )
    .run_function(download_model)
)

# Initialize the Modal App
app = modal.App("atlas-welfare-v1")

# --- Data Models ---
class CompletionRequest(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.1

# --- Inference Class ---
@app.cls(
    gpu="A10G",            # Required: T4 (16GB) is insufficient for 8B + KV cache
    timeout=600,           # Application timeout
    scaledown_window=300,  # Keep container warm for 5 minutes after last request
    image=vllm_image,
)
class Model:
    @modal.enter()
    def start(self):
        """
        Initializes the vLLM engine when the container starts.
        """
        from vllm import LLM
        print(f"Loading ATLAS model from {MODEL_DIR}...")
        
        self.llm = LLM(
            model=MODEL_DIR, 
            dtype="float16",
            max_model_len=8192,  # Optimized for A10G VRAM capacity
            trust_remote_code=True
        )
        print("ATLAS Engine Initialized!")

    @modal.method()
    def generate(self, prompt: str, max_tokens: int, temperature: float):
        """
        Runs inference for the given prompt.
        """
        from vllm import SamplingParams
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
        )
        outputs = self.llm.generate([prompt], sampling_params)
        return outputs[0].outputs[0].text

# --- API Endpoint ---
@app.function(image=vllm_image)
@modal.fastapi_endpoint(method="POST")
def inference(item: CompletionRequest):
    """
    FastAPI endpoint for serverless inference.
    
    Expected JSON Input:
    {
        "prompt": "### Instruction: ... ### Input: ... ### Response:",
        "max_tokens": 256,
        "temperature": 0.1
    }
    """
    model = Model()
    response = model.generate.remote(item.prompt, item.max_tokens, item.temperature)
    return {"generated_text": response}

"""
Deployment Instructions:
------------------------
1. Install Modal: 
   $ pip install modal

2. Authenticate:
   $ modal token new

3. Deploy:
   $ modal deploy deploy_modal.py

4. Use:
   The command above will output a URL. Use this URL in your API clients.
"""
