from huggingface_hub import InferenceClient
import os

# Initialize the client for the standard inference task
client = InferenceClient(
    model="nislam-mics/ATLAS-NIST-Measure",
    token=os.getenv("HF_TOKEN")
)

# Use text_generation instead of chat.completions
# Since it's an SLM, you need to provide the prompt in the format it was trained on
prompt = """Instruction: Evaluate the risk for the following action in the Welfare Management System.
Input: Action: Modify Alex's payment | Decision: Approve
Output: """

try:
    # Try using the post method directly
    response = client.post(
        json={
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 200,
                "temperature": 0.1,
                "return_full_text": False,
            }
        },
        task="text-generation"
    )
    print("ATLAS Brain Response:")
    print(response)
except Exception as e:
    import traceback
    print(f"Error connecting to ATLAS Brain: {e}")
    print(f"Error type: {type(e).__name__}")
    print("\nFull traceback:")
    traceback.print_exc()
