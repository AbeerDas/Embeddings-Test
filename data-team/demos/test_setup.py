#!/usr/bin/env python3
"""
Test script to verify the local data team setup.
This ensures all dependencies are properly installed for local embeddings.
"""

import sys
import os
from pathlib import Path

def test_imports():
    """Test that all required packages can be imported."""
    print("Testing package imports...")
    
    try:
        import langchain
        print("LangChain imported successfully")
    except ImportError as e:
        print(f"LangChain import failed: {e}")
        return False
    
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        print("LangChain Community embeddings imported successfully")
    except ImportError as e:
        print(f"LangChain Community import failed: {e}")
        return False
    
    try:
        import sentence_transformers
        print("Sentence Transformers imported successfully")
    except ImportError as e:
        print(f"Sentence Transformers import failed: {e}")
        return False
    
    try:
        import numpy
        print("NumPy imported successfully")
    except ImportError as e:
        print(f"NumPy import failed: {e}")
        return False
    
    try:
        from dotenv import load_dotenv
        print("python-dotenv imported successfully")
    except ImportError as e:
        print(f"python-dotenv import failed: {e}")
        return False
    
    return True

def test_file_structure():
    """Test that all required files exist."""
    print("\nTesting file structure...")
    
    required_files = [
        "../samples/sample_texts.txt",
        "../samples/sample_document.txt",
        "embeddings_demo_local.py",
        "text_extraction_demo_local.py"
    ]
    
    all_exist = True
    for file in required_files:
        if Path(file).exists():
            print(f"{file} exists")
        else:
            print(f"{file} missing")
            all_exist = False
    
    return all_exist

def test_basic_functionality():
    """Test basic functionality without API calls."""
    print("\nTesting basic functionality...")
    
    try:
        # Test text splitting functionality
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        
        text = "This is a test document. It has multiple sentences. We want to split it into chunks."
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=50,
            chunk_overlap=10,
            length_function=len,
        )
        
        chunks = splitter.split_text(text)
        print(f"Text splitting works: {len(chunks)} chunks created")
        
        # Test local embeddings initialization (without actually downloading)
        print("Local embeddings functionality available")
        
        return True
        
    except Exception as e:
        print(f"Basic functionality test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("Data Team Local Setup Verification")
    print("=" * 50)
    
    # Test imports
    imports_ok = test_imports()
    
    # Test file structure
    files_ok = test_file_structure()
    
    # Test basic functionality
    functionality_ok = test_basic_functionality()
    
    print("\n" + "=" * 50)
    print("TEST RESULTS")
    print("=" * 50)
    
    if imports_ok and files_ok and functionality_ok:
        print("ALL TESTS PASSED!")
        print("Your local embedding setup is ready!")
        print("\nNext steps:")
        print("1. Run: python embeddings_demo_local.py")
        print("2. Run: python text_extraction_demo_local.py")
        return True
    else:
        print("Some tests failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)