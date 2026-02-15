from huggingface_hub import InferenceClient
import os

# Initialize the client for the standard inference task
client = InferenceClient(
    model="nislam-mics/ATLAS-NIST-Measure",
    token=os.getenv("HF_TOKEN") # Ensure this token has 'Inference' permissions
)

# Use text_generation instead of chat.completions
# Since it's an SLM, you need to provide the prompt in the format it was trained on
prompt = """Instruction: Evaluate the risk for the following action in the Welfare Management System.
Input: Action: Modify Alex's payment | Decision: Approve
Output: """

try:
    response = client.text_generation(
        prompt,
        max_new_tokens=200,
        temperature=0.1,
        stop=["}"],  # Use 'stop' instead of deprecated 'stop_sequences'
        stream=False,  # Disable streaming to avoid provider issues
    )
    print("ATLAS Brain Response:")
    print(response)
except Exception as e:
    import traceback
    print(f"Error connecting to ATLAS Brain: {e}")
    print(f"Error type: {type(e).__name__}")
    print("\nFull traceback:")
    traceback.print_exc()
