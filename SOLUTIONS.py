"""
ATLAS-NIST-Measure-Merged Inference Script
===========================================

ISSUE SUMMARY:
The model 'nislam-mics/ATLAS-NIST-Measure-Merged' is not available through:
1. HuggingFace Serverless Inference API (router.huggingface.co) 
2. The old deprecated API endpoint (api-inference.huggingface.co)
3. Local inference with transformers (PyTorch not available for Python 3.14)

RECOMMENDED SOLUTIONS:

Option 1: Deploy a Dedicated Inference Endpoint
-----------------------------------------------
1. Go to: https://huggingface.co/nislam-mics/ATLAS-NIST-Measure-Merged
2. Click "Deploy" → "Inference Endpoints"
3. Choose your hardware (GPU recommended for faster inference)
4. Once deployed, use the endpoint URL with your token

Example code for dedicated endpoint:
```python
import requests

API_URL = "YOUR_INFERENCE_ENDPOINT_URL_HERE"  # From your deployment
headers = {"Authorization": f"Bearer {os.getenv('HF_TOKEN')}"}

payload = {
    "inputs": "Your prompt here",
    "parameters": {
        "max_new_tokens": 200,
        "temperature": 0.1
    }
}

response = requests.post(API_URL, headers=headers, json=payload)
print(response.json())
```

Option 2: Use Python 3.11 or 3.12 for Local Inference
-----------------------------------------------------
PyTorch is not yet available for Python 3.14. To run the model locally:

1. Create a new environment with Python 3.11 or 3.12:
   ```bash
   python3.11 -m venv venv_py311
   source venv_py311/bin/activate
   pip install transformers torch accelerate
   python test_atlas_local.py
   ```

Option 3: Request Provider Support
----------------------------------
Vote for the model to be added to Inference Providers:
https://huggingface.co/spaces/huggingface/InferenceSupport/discussions/new

Option 4: Use a Different Similar Model
---------------------------------------
If you need immediate results, you could try using a similar publicly available
model through the serverless API, such as Meta's Llama models or other text
generation models available at: https://huggingface.co/models?pipeline_tag=text-generation

Option 5: Use Ollama Locally
----------------------------
If you have Ollama installed, you can pull and run Llama models locally:
```bash
ollama pull llama3.1:8b
ollama run llama3.1:8b "Your prompt here"
```

NEXT STEPS:
-----------
Please let me know which option you'd like to pursue, and I can help you implement it.
"""

print(__doc__)
