import requests
import json

# Using HuggingFace's new router with OpenAI-compatible API
# Documentation: https://huggingface.co/docs/api-inference/index
API_URL = "https://router.huggingface.co/v1/chat/completions"
headers = {
    "Authorization": f"Bearer {os.getenv('HF_TOKEN')}",
    "Content-Type": "application/json"
}

# Prompt in the format the model was trained on
prompt = """Instruction: Evaluate the risk for the following action in the Welfare Management System.
Input: Action: Modify Alex's payment | Decision: Approve
Output: """

# Using OpenAI-compatible format
payload = {
    "model": "nislam-mics/ATLAS-NIST-Measure-Merged",
    "messages": [
        {"role": "user", "content": prompt}
    ],
    "max_tokens": 200,
    "temperature": 0.1,
}

try:
    print(f"Calling: {API_URL}")
    print(f"Model: nislam-mics/ATLAS-NIST-Measure-Merged\n")
    
    response = requests.post(API_URL, headers=headers, json=payload, timeout=120)
    
    print(f"Status Code: {response.status_code}\n")
    
    if response.status_code == 200:
        result = response.json()
        print("ATLAS Brain Response:")
        if 'choices' in result and len(result['choices']) > 0:
            print(result['choices'][0]['message']['content'])
        else:
            print(json.dumps(result, indent=2))
    else:
        print(f"Error: {response.status_code}")
        print(f"Response: {response.text}")
        
        if response.status_code == 503:
            print("\nModel might be loading. Please wait a moment and try again.")
        elif response.status_code == 401:
            print("\nAuthentication failed. Please check your token permissions.")
        elif response.status_code == 404:
            print("\nModel not found or not accessible via this endpoint.")
            print("The model might be private or not support serverless inference.")
        
except Exception as e:
    import traceback
    print(f"Error connecting to ATLAS Brain: {e}")
    print(f"Error type: {type(e).__name__}")
    print("\nFull traceback:")
    traceback.print_exc()
