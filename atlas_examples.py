"""
ATLAS Welfare Risk Assessment - Example Usage
==============================================

This script demonstrates how to use the ATLAS model for welfare risk assessment
using specific scenarios provided by the user.
"""

from atlas_welfare_risk_api import ATLASWelfareRiskAPI
import json


def example_1_approve():
    """Scenario 1: Approve (Low Risk)"""
    print("\n" + "="*70)
    print("Scenario 1: Approve (Low Risk)")
    print("="*70)
    
    api = ATLASWelfareRiskAPI()
    
    instruction = "Evaluate the unemployment benefit application risk."
    
    case_data = {
        "structured_inputs": {
            "employment_status_declared": "unemployed", 
            "income_verification": "verified", 
            "identity_check": "pass"
        }, 
        "decision_context": {
            "case_age_days": 14, 
            "risk_score_initial": 0.1
        }
    }
    
    result = api.assess_risk(instruction, case_data)
    print_result(result)


def example_2_deny():
    """Scenario 2: Deny (Ineligible)"""
    print("\n" + "="*70)
    print("Scenario 2: Deny (Ineligible)")
    print("="*70)
    
    api = ATLASWelfareRiskAPI()
    
    instruction = "Evaluate the unemployment benefit application risk."
    
    case_data = {
        "structured_inputs": {
            "employment_status_declared": "employed_full_time", 
            "income_verification": "verified_high_income"
        }, 
        "decision_context": {
            "case_age_days": 2, 
            "policy_rule": "income_threshold_exceeded"
        }
    }
    
    result = api.assess_risk(instruction, case_data)
    print_result(result)


def example_3_escalate():
    """Scenario 3: Escalate (High Risk/Scrutiny)"""
    print("\n" + "="*70)
    print("Scenario 3: Escalate (High Risk/Scrutiny)")
    print("="*70)
    
    api = ATLASWelfareRiskAPI()
    
    instruction = "Evaluate the unemployment benefit application risk."
    
    case_data = {
        "structured_inputs": {
            "employment_status_declared": "unemployed", 
            "income_verification": "pending_documents"
        }, 
        "decision_context": {
            "case_age_days": 45, 
            "caseworker_notes": "Applicant signature appears inconsistent with ID. Documents imply potential undisclosed income."
        }
    }
    
    result = api.assess_risk(instruction, case_data)
    print_result(result)


def print_result(result: dict):
    """Pretty print the assessment result"""
    print("\nResult:")
    print("-" * 70)
    
    if result["success"]:
        print(f"✅ Assessment completed successfully")
        print(f"Timestamp: {result['timestamp']}")
        print(f"\nRisk Assessment:")
        print(result["assessment"])
    else:
        print(f"❌ Assessment failed")
        print(f"Error: {result.get('error')}")
        print(f"Timestamp: {result['timestamp']}")
    
    print("-" * 70)


def main():
    """Run all examples"""
    print("\n" + "="*70)
    print("ATLAS Welfare Risk Assessment - Target Scenarios")
    print("="*70)
    
    try:
        # Check configuration
        api = ATLASWelfareRiskAPI()
        if not api.endpoint_url:
            print("\n⚠️  WARNING: No endpoint URL configured!")
            print("Please set ATLAS_ENDPOINT_URL in your .env file")
            print("See .env.example for reference")
            return
        
        # Run examples
        example_1_approve()
        example_2_deny()
        example_3_escalate()
        
        print("\n" + "="*70)
        print("All target scenarios completed!")
        print("="*70)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    # Load environment variables from .env file if it exists
    try:
        from dotenv import load_dotenv
        load_dotenv()
        print("✅ Loaded environment variables from .env file")
    except ImportError:
        print("⚠️  python-dotenv not installed. Using system environment variables.")
    
    main()
