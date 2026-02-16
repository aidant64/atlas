# ATLAS Welfare Risk Assessment API

Production-ready Python API for the ATLAS-NIST-Measure model - a specialized AI model for welfare and public service decision-making with 85% validated accuracy. This instance is deployed on **Modal Serverless GPU** (A10G) for high-performance inference.

## 🚀 Quick Start (Live Instance)

The project is currently configured to use a live serverless endpoint.

## 💻 Client Setup (Run Locally)

Use these steps to set up the project on your local machine or a new server to **consume** the API.

### 1. Initialize Environment

```bash
# Clone the repository (if you haven't already)
git clone https://github.com/aidant64/atlas.git
cd atlas

# Create a virtual environment (keeps dependencies isolated)
python3 -m venv venv

# Activate the environment
source venv/bin/activate

# Install required libraries
pip install -r requirements.txt
```

### 2. Configure Credentials

```bash
# Copy the template
cp .env.example .env

# Open .env and add your keys:
# ATLAS_ENDPOINT_URL=... (URL of the deployed Modal/HF endpoint)
# HF_TOKEN=...           (Your HuggingFace Token)
```

### 3. Verify Connection

```bash
python atlas_welfare_risk_api.py --test-connection
```

---

## ☁️ Model Deployment (Serverless Backend)

This project uses **Modal** to provide a serverless GPU endpoint. You only need to do this if you want to host your own instance of the model.

### Current Stack

- **Model**: `nislam-mics/ATLAS-NIST-Measure-Merged` (Standalone 16GB)
- **Infrastructure**: Modal Serverless (Nvidia A10G)

### Deploying a New Instance

If you want to deploy a fresh backend server:

1. **Install Modal**: `pip install modal`
2. **Authenticate**:

   ```bash
   # Browser-based login
   modal token new

   # OR manual token entry (if you have the token string)
   # modal token set --token-id <id> --token-secret <secret>
   ```

3. **Deploy**:

   ```bash
   modal deploy deploy_modal.py
   ```

   *Note: This will use the token configured above. You do not need to add your Modal token to `.env` unless you are setting up CI/CD.*

4. **Update Client**: Copy the URL returned by the deployment command into your `.env` file as `ATLAS_ENDPOINT_URL`.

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
