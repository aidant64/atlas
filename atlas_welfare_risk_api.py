from typing import Dict, Any, Optional
import requests
import json
import os
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('ATLAS-API')


class ATLASWelfareRiskAPI:
    """
    Production API client for ATLAS-NIST-Measure welfare risk assessment model.
    
    This model is specifically trained for welfare and public service decision-making,
    with 85% accuracy on unemployment benefit risk assessment.
    """
    
    def __init__(
        self,
        endpoint_url: Optional[str] = None,
        hf_token: Optional[str] = None,
        model_name: str = "nislam-mics/ATLAS-NIST-Measure"
    ):
        """
        Initialize the ATLAS API client.
        
        Args:
            endpoint_url: HuggingFace Inference Endpoint URL (will use env var if not provided)
            hf_token: HuggingFace API token (will use env var if not provided)
            model_name: Model identifier
        """
        self.endpoint_url = endpoint_url or os.getenv('ATLAS_ENDPOINT_URL')
        self.hf_token = hf_token or os.getenv('HF_TOKEN')
        self.model_name = model_name
        
        if not self.hf_token:
            raise ValueError("HF_TOKEN must be provided or set in environment")
        
        if not self.endpoint_url:
            logger.warning("No endpoint URL provided. Set ATLAS_ENDPOINT_URL or pass endpoint_url parameter.")
        
        self.headers = {
            "Authorization": f"Bearer {self.hf_token}",
            "Content-Type": "application/json"
        }
    
    def format_prompt(self, instruction: str, input_data: Dict[str, Any]) -> str:
        """
        Format the prompt according to ATLAS model requirements.
        
        The model expects the Alpaca-style prompt format:
        ### Instruction: [task description]
        ### Input: [JSON data]
        ### Response:
        
        Args:
            instruction: The task instruction
            input_data: Dictionary containing case data
            
        Returns:
            Formatted prompt string
        """
        prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{json.dumps(input_data, indent=2)}

### Response:
"""
        return prompt
    
    def assess_risk(
        self,
        instruction: str,
        case_data: Dict[str, Any],
        max_tokens: int = 256,
        temperature: float = 0.1,
        timeout: int = 300
    ) -> Dict[str, Any]:
        """
        Assess welfare risk for a given case.
        
        Args:
            instruction: Description of the assessment task
            case_data: Dictionary containing case information (structured_inputs, decision_context, etc.)
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (lower = more deterministic)
            timeout: Request timeout in seconds
            
        Returns:
            Dictionary containing the assessment result and metadata
        """
        if not self.endpoint_url:
            raise ValueError("Endpoint URL not configured. Please deploy an inference endpoint first.")
        
        # Format the prompt
        prompt = self.format_prompt(instruction, case_data)
        
        # Determine payload format based on endpoint
        if "modal.run" in self.endpoint_url:
            # Modal endpoint format (from deploy_modal.py)
            payload = {
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature
            }
        else:
            # HuggingFace Inference Endpoint format
            payload = {
                "inputs": prompt,
                "parameters": {
                    "max_new_tokens": max_tokens,
                    "temperature": temperature,
                    "return_full_text": False,
                }
            }
        
        # Log the request (without sensitive data)
        logger.info(f"Assessing risk for case: {case_data.get('decision_context', {}).get('case_id', 'N/A')}")
        
        try:
            # Make API request
            response = requests.post(
                self.endpoint_url,
                headers=self.headers,
                json=payload,
                timeout=timeout
            )
            
            response.raise_for_status()
            result = response.json()
            
            # Parse the response
            if "generated_text" in result:
                # Modal or generic format often returns this
                generated_text = result["generated_text"]
            elif isinstance(result, list) and len(result) > 0:
                # HF format
                generated_text = result[0].get('generated_text', '')
            else:
                generated_text = str(result)
            
            # Return structured response
            return {
                "success": True,
                "assessment": generated_text,
                "raw_response": result,
                "timestamp": datetime.utcnow().isoformat(),
                "model": self.model_name,
                "prompt_length": len(prompt)
            }
            
        except requests.exceptions.Timeout:
            logger.error("Request timeout")
            return {
                "success": False,
                "error": "Request timeout",
                "timestamp": datetime.utcnow().isoformat()
            }
        except requests.exceptions.HTTPError as e:
            logger.error(f"HTTP error: {e.response.status_code} - {e.response.text}")
            return {
                "success": False,
                "error": f"HTTP {e.response.status_code}: {e.response.text}",
                "timestamp": datetime.utcnow().isoformat()
            }
        except Exception as e:
            logger.error(f"Unexpected error: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
    
    def test_connection(self) -> bool:
        """
        Test the connection to the inference endpoint.
        
        Returns:
            True if connection successful, False otherwise
        """
        if not self.endpoint_url:
            logger.error("No endpoint URL configured")
            return False
        
        logger.info("Testing connection to ATLAS endpoint...")
        
        # Simple test case
        test_instruction = "Evaluate the risk for this test case."
        test_data = {
            "structured_inputs": {
                "test": "connection"
            }
        }
        
        result = self.assess_risk(test_instruction, test_data, max_tokens=50)
        
        if result["success"]:
            logger.info("✅ Connection successful!")
            return True
        else:
            logger.error(f"❌ Connection failed: {result.get('error')}")
            return False


# CLI Interface
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="ATLAS Welfare Risk Assessment API")
    parser.add_argument('--test-connection', action='store_true', help='Test endpoint connection')
    parser.add_argument('--test-case', action='store_true', help='Run with sample welfare case')
    
    args = parser.parse_args()
    
    # Load environment variables
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    
    # Initialize API
    try:
        api = ATLASWelfareRiskAPI()
    except ValueError as e:
        print(f"Configuration Error: {e}")
        print("\nPlease set the following environment variables:")
        print("  - HF_TOKEN: Your HuggingFace API token")
        print("  - ATLAS_ENDPOINT_URL: Your deployed inference endpoint URL")
        print("\nOr create a .env file based on .env.example")
        exit(1)
    
    # Test connection
    if args.test_connection:
        success = api.test_connection()
        exit(0 if success else 1)
    
    # Test with sample case
    if args.test_case:
        print("Running sample welfare risk assessment...\n")
        
        instruction = "Evaluate the risk for the following unemployment benefit application."
        case_data = {
            "structured_inputs": {
                "employment_status_declared": "unemployed",
                "income_verification": "verified",
                "previous_claims": 0,
                "documentation_complete": True
            },
            "decision_context": {
                "case_id": "TEST-001",
                "case_age_days": 10,
                "caseworker_notes": "Standard application, all documents verified."
            }
        }
        
        result = api.assess_risk(instruction, case_data)
        
        print("=" * 60)
        print("ATLAS RISK ASSESSMENT RESULT")
        print("=" * 60)
        print(f"Status: {'✅ Success' if result['success'] else '❌ Failed'}")
        print(f"Timestamp: {result['timestamp']}")
        
        if result['success']:
            print(f"\nAssessment:\n{result['assessment']}")
        else:
            print(f"\nError: {result.get('error')}")
        
        print("=" * 60)
        exit(0 if result['success'] else 1)
    
    # Default: show usage
    parser.print_help()
