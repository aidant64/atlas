import requests
import json

# API setup
API_URL = "https://router.huggingface.co/models/nislam-mics/ATLAS-NIST-Measure"
headers = {"Authorization": f"Bearer {os.getenv('HF_TOKEN')}"}

# Prompt in the format the model was trained on
prompt = """Instruction: Evaluate the risk for the following action in the Welfare Management System.
Input: Action: Modify Alex's payment | Decision: Approve
Output: """

# Prepare the request payload
payload = {
    "inputs": prompt,
    "parameters": {
        "max_new_tokens": 200,
        "temperature": 0.1,
        "return_full_text": False,
    }
}

try:
    response = requests.post(API_URL, headers=headers, json=payload, timeout=60)
    
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print("\nATLAS Brain Response:")
        if isinstance(result, list) and len(result) > 0:
            print(result[0].get('generated_text', result[0]))
        else:
            print(json.dumps(result, indent=2))
    else:
        print(f"\nError: {response.status_code}")
        print(f"Response: {response.text}")
        
except Exception as e:
    import traceback
    print(f"Error connecting to ATLAS Brain: {e}")
    print(f"Error type: {type(e).__name__}")
    print("\nFull traceback:")
    traceback.print_exc()
