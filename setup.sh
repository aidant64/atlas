#!/bin/bash

# ATLAS Model Setup Script
# This script helps you set up and configure the ATLAS Welfare Risk Assessment API

set -e  # Exit on error

echo "=================================================="
echo "ATLAS Welfare Risk Assessment - Setup"
echo "=================================================="
echo ""

# Check if we're in the right directory
if [ ! -f "atlas_welfare_risk_api.py" ]; then
    echo "❌ Error: Please run this script from the atlas directory"
    exit 1
fi

# Step 1: Create .env file
echo "Step 1: Setting up environment configuration..."
if [ -f ".env" ]; then
    echo "⚠️  .env file already exists. Skipping creation."
    echo "   If you need to update it, edit .env manually or delete it and re-run this script."
else
    cp .env.example .env
    echo "✅ Created .env file from template"
fi

echo ""

# Step 2: Install dependencies
echo "Step 2: Installing Python dependencies..."
if [ -d "venv" ]; then
    source venv/bin/activate
    pip install -q requests python-dotenv
    echo "✅ Dependencies installed in virtual environment"
else
    echo "⚠️  No virtual environment found. Installing globally..."
    pip3 install -q requests python-dotenv
    echo "✅ Dependencies installed"
fi

echo ""

# Step 3: Deployment instructions
echo "=================================================="
echo "Step 3: Deploy Inference Endpoint"
echo "=================================================="
echo ""
echo "You need to deploy the ATLAS model on HuggingFace:"
echo ""
echo "1. Open this URL in your browser:"
echo "   https://huggingface.co/nislam-mics/ATLAS-NIST-Measure"
echo ""
echo "2. Click 'Deploy' → 'Inference Endpoints'"
echo ""
echo "3. Configure your endpoint:"
echo "   - Instance Type: CPU (for testing/MVP)"
echo "   - Region: Choose closest to you"
echo "   - Min/Max replicas: 1/1"
echo ""
echo "4. Click 'Create Endpoint' (takes ~5 minutes)"
echo ""
echo "5. Once deployed, copy the endpoint URL"
echo ""
echo "6. Edit .env file and paste the URL:"
echo "   ATLAS_ENDPOINT_URL=<your-endpoint-url-here>"
echo ""
echo "=================================================="
echo ""

# Step 4: Test readiness
echo "Checking setup readiness..."
echo ""

# Check if .env has endpoint URL
if grep -q "ATLAS_ENDPOINT_URL=$" .env 2>/dev/null; then
    echo "⚠️  ATLAS_ENDPOINT_URL is not set in .env file"
    echo "   Please complete Step 3 above to deploy the endpoint"
    echo ""
    echo "After deployment, run:"
    echo "  python atlas_welfare_risk_api.py --test-connection"
else
    echo "✅ Configuration looks good!"
    echo ""
    echo "Next steps:"
    echo "  1. Test connection: python atlas_welfare_risk_api.py --test-connection"
    echo "  2. Run test case: python atlas_welfare_risk_api.py --test-case"
    echo "  3. Try examples: python atlas_examples.py"
fi

echo ""
echo "=================================================="
echo "Setup complete! See README.md for usage examples."
echo "=================================================="
