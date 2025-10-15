#!/bin/bash

# Data Team Demo Runner
# Easy script to run the local embedding demos

echo "Data Team: Local Embedding Demos"
echo "================================"

# Check if we're in the right directory
if [ ! -f "requirements.txt" ]; then
    echo "Error: Please run this script from the data-team directory"
    exit 1
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

echo ""
echo "Choose a demo to run:"
echo "1. Basic Embeddings Demo (individual sentences)"
echo "2. Full Pipeline Demo (document processing)"
echo "3. Run both demos"
echo "4. Exit"
echo ""

read -p "Enter your choice (1-4): " choice

case $choice in
    1)
        echo "Running Basic Embeddings Demo..."
        python demos/embeddings_demo_simple.py
        ;;
    2)
        echo "Running Full Pipeline Demo..."
        python demos/text_extraction_demo_simple.py
        ;;
    3)
        echo "Running Basic Embeddings Demo..."
        python demos/embeddings_demo_simple.py
        echo ""
        echo "Running Full Pipeline Demo..."
        python demos/text_extraction_demo_simple.py
        ;;
    4)
        echo "Goodbye!"
        exit 0
        ;;
    *)
        echo "Invalid choice. Please run the script again."
        exit 1
        ;;
esac

echo ""
echo "Demo completed!"
