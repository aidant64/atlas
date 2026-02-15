import requests
import json

# API setup - using the new router endpoint
# Based on HF docs, serverless inference uses: https://router.huggingface.co/v1/<model-id>
API_URL = "https://router.huggingface.co/v1/nislam-mics/ATLAS-NIST-Measure"
headers = {
    "Authorization": f"Bearer {os.getenv('HF_TOKEN')}",
    "Content-Type": "application/json"
}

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
    },
    "options": {
        "wait_for_model": True  # Wait if model is loading
    }
}

try:
    print(f"Calling: {API_URL}")
    print(f"Payload: {json.dumps(payload, indent=2)}\n")
    
    response = requests.post(API_URL, headers=headers, json=payload, timeout=120)
    
    print(f"Status Code: {response.status_code}")
    print(f"Response Headers: {dict(response.headers)}\n")
    
    if response.status_code == 200:
        result = response.json()
        print("ATLAS Brain Response:")
        if isinstance(result, list) and len(result) > 0:
            print(result[0].get('generated_text', result[0]))
        else:
            print(json.dumps(result, indent=2))
    else:
        print(f"Error: {response.status_code}")
        print(f"Response: {response.text}")
        
        # If we got redirected, try to show the error details
        if response.status_code == 503:
            print("\nModel might be loading. The 'wait_for_model' option should handle this.")
        elif response.status_code == 401:
            print("\nAuthentication failed. Please check your token permissions.")
        elif response.status_code == 404:
            print("\nModel not found. Please verify the model name.")
        
except Exception as e:
    import traceback
    print(f"Error connecting to ATLAS Brain: {e}")
    print(f"Error type: {type(e).__name__}")
    print("\nFull traceback:")
    traceback.print_exc()
