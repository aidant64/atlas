from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Model configuration
model_name = "nislam-mics/ATLAS-NIST-Measure-Merged"
hf_token = os.getenv("HF_TOKEN")

print(f"Loading model: {model_name}")
print("This may take a few minutes on first run...\n")

try:
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        token=hf_token,
        trust_remote_code=True
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        token=hf_token,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True
    )
    
    print("Model loaded successfully!\n")
    
    # Prepare the prompt
    prompt = """Instruction: Evaluate the risk for the following action in the Welfare Management System.
Input: Action: Modify Alex's payment | Decision: Approve
Output: """
    
    print("Prompt:")
    print(prompt)
    print("\nGenerating response...")
    
    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt")
    
    # Move to same device as model
    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    # Generate response
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Decode the response
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the generated part (remove the prompt)
    generated_text = response[len(prompt):]
    
    print("\nATLAS Brain Response:")
    print(generated_text)
    
except Exception as e:
    import traceback
    print(f"\nError: {e}")
    print(f"Error type: {type(e).__name__}")
    print("\nFull traceback:")
    traceback.print_exc()
    print("\n" + "="*60)
    print("TROUBLESHOOTING:")
    print("="*60)
    print("1. Make sure you have enough RAM (model might be large)")
    print("2. Install required packages: pip install transformers torch accelerate")
    print("3. Verify your HuggingFace token has access to this model")
    print("4. Check if the model exists: https://huggingface.co/nislam-mics/ATLAS-NIST-Measure-Merged")
