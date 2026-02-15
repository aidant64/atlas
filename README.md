# ATLAS Welfare Risk Assessment API

Production-ready Python API for the ATLAS-NIST-Measure model - a specialized AI model for welfare and public service decision-making with 85% validated accuracy. This instance is deployed on **Modal Serverless GPU** (A10G) for high-performance inference.

## 🚀 Quick Start (Live Instance)

The project is currently configured to use a live serverless endpoint.

### 1. Setup Environment

```bash
cd /Users/nislam/Documents/Berkeley/atlas
source venv/bin/activate
# Dependencies should already be installed
# Check .env has ATLAS_ENDPOINT_URL set to naveedulislam-15225--atlas-welfare-v1-inference.modal.run
```

### 2. Verify Connection

```bash
python atlas_welfare_risk_api.py --test-connection
```

### 3. Run Welfare Scenarios

```bash
python atlas_examples.py
```

---

## 🛠 Deployment Information (Modal)

This project uses **Modal** to provide a serverless GPU endpoint that scales to zero when not in use.

### Current Stack

- **Model**: `nislam-mics/ATLAS-NIST-Measure-Merged` (Standalone 16GB)
- **Engine**: vLLM 0.7.2 (Optimized for Llama 3.1)
- **Hardware**: Nvidia A10G (24GB VRAM)
- **Optimization**: Context window capped at 8,192 tokens for maximum stability.

### Deploying Your Own Changes

If you modify `deploy_modal.py`, redeploy using:

```bash
modal deploy deploy_modal.py
```

---

## 📂 File Structure

- **`atlas_welfare_risk_api.py`** - Main API client with Modal/FastAPI support, error handling, and audit logging.
- **`atlas_examples.py`** - Three realistic welfare assessment scenarios (Standard, Complex, and Payment Modification).
- **`deploy_modal.py`** - The serverless deployment configuration.
- **`.env`** - Actual configuration (Endpoint URL and HF Token).
- **`README.md`** - This guide.

---

## 📖 API Usage

### Basic Python Integration

```python
from atlas_welfare_risk_api import ATLASWelfareRiskAPI

api = ATLASWelfareRiskAPI()

case_data = {
    "structured_inputs": {"employment_status_declared": "unemployed", "income_verification": "verified"},
    "decision_context": {"case_id": "UB-2024-X", "case_age_days": 10}
}

result = api.assess_risk("Evaluate the risk for this application.", case_data)
print(result["assessment"])
```

## 📊 Model Information

- **Basis**: Llama 3.1 8B Instruct (Fine-tuned on 3,000 welfare-specific samples)
- **Validated Accuracy**: 85%
- **F1 Score**: 0.8522
- **Key Insight**: 100% precision on `auto_approve` signals, enabling reliable low-risk automation.

---
*Last Updated: February 15, 2026*
