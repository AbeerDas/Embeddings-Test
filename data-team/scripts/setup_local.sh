#!/bin/bash

# Data Team Local Setup Script
# Sets up environment for local embedding demos (no API calls required)

echo "Data Team Local Setup Script"
echo "============================"

# Check if we're in the right directory
if [ ! -f "requirements.txt" ]; then
    echo "Error: Please run this script from the data-team directory"
    exit 1
fi

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "Installing dependencies for local embeddings..."
pip install -r requirements.txt

# Run setup test
echo "Running setup verification..."
python demos/test_setup.py

echo ""
echo "Setup complete! Your local embedding environment is ready."
echo ""
echo "To run the local demos:"
echo "1. Basic local embedding demo:"
echo "   python demos/embeddings_demo_local.py"
echo ""
echo "2. Full pipeline local demo:"
echo "   python demos/text_extraction_demo_local.py"
echo ""
echo "These demos use real local models - no API calls required!"
