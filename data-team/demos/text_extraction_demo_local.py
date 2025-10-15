#!/usr/bin/env python3
"""
Data Team: Local Text Extraction and Embedding Demo (No API Calls Required)
=========================================================================

This script demonstrates the complete pipeline from file input to real embedding generation.
Uses local sentence-transformers models through LangChain - no API calls, no quotas.

Author: Abeer (Data Team)
"""

import os
import sys
import time
import numpy as np
from pathlib import Path
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def extract_text_from_txt(file_path):
    """Extract text from a .txt file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None

def extract_text_from_pdf(file_path):
    """Extract text from a .pdf file."""
    try:
        import PyPDF2
        text = ""
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        return text.strip()
    except ImportError:
        print("PyPDF2 not installed. Install with: pip install PyPDF2")
        return None
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None

def process_text_to_embeddings(text, embeddings, chunk_size=500, chunk_overlap=50):
    """Process text into chunks and generate real local embeddings for each chunk."""
    
    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    
    chunks = text_splitter.split_text(text)
    
    print(f"Text split into {len(chunks)} chunks")
    
    # Generate real local embeddings for each chunk
    chunk_embeddings = []
    total_processing_time = 0
    
    for i, chunk in enumerate(chunks):
        print(f"\nProcessing chunk {i+1}/{len(chunks)}:")
        print(f"   Content: '{chunk[:100]}{'...' if len(chunk) > 100 else ''}'")
        
        try:
            print("   Generating embedding with local model...")
            start_time = time.time()
            
            embedding = embeddings.embed_query(chunk)
            
            end_time = time.time()
            processing_time = end_time - start_time
            total_processing_time += processing_time
            
            chunk_embeddings.append({
                'chunk_id': i,
                'text': chunk,
                'embedding': embedding,
                'embedding_length': len(embedding),
                'processing_time': processing_time
            })
            
            print(f"   Embedding generated in {processing_time:.4f} seconds")
            print(f"   Embedding length: {len(embedding)}")
            print(f"   First 5 values: {[round(x, 6) for x in embedding[:5]]}")
            
        except Exception as e:
            print(f"   Error: {e}")
    
    print(f"\nTotal processing time: {total_processing_time:.4f} seconds")
    return chunk_embeddings

def calculate_similarities(chunk_embeddings):
    """Calculate similarities between chunks."""
    if len(chunk_embeddings) < 2:
        return
    
    print(f"\nCalculating similarities between chunks...")
    
    for i in range(len(chunk_embeddings)):
        for j in range(i + 1, len(chunk_embeddings)):
            vec1 = np.array(chunk_embeddings[i]['embedding'])
            vec2 = np.array(chunk_embeddings[j]['embedding'])
            
            # Calculate cosine similarity
            cosine_sim = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
            
            print(f"Chunk {i+1} vs Chunk {j+1}:")
            print(f"  Cosine similarity: {cosine_sim:.6f}")
            print(f"  Content preview: '{chunk_embeddings[i]['text'][:50]}...' vs '{chunk_embeddings[j]['text'][:50]}...'")

def main():
    """Main function to demonstrate real local text extraction and embedding."""
    
    print("Data Team: Local Text Extraction & Embedding Demo")
    print("=" * 70)
    print("Using local sentence-transformers model - NO API CALLS!")
    print("=" * 70)
    
    # Initialize local embeddings
    print("\nInitializing local embeddings model...")
    print("Downloading model (first time only)...")
    
    try:
        # Use a lightweight but effective model
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},  # Use CPU to avoid GPU requirements
            encode_kwargs={'normalize_embeddings': True}
        )
        print("Local embeddings model initialized successfully")
    except Exception as e:
        print(f"Error initializing embeddings: {e}")
        return
    
    # Use the sample document
    sample_file = Path("../samples/sample_document.txt")
    
    if not sample_file.exists():
        print(f"Error: {sample_file} not found. Please create the sample document.")
        return
    
    # Extract text from file
    print(f"\nExtracting text from {sample_file}...")
    text = extract_text_from_txt(sample_file)
    
    if not text:
        print("Failed to extract text from file.")
        return
    
    print(f"Extracted {len(text)} characters of text")
    print(f"Preview: '{text[:200]}{'...' if len(text) > 200 else ''}'")
    
    # Process text into embeddings
    print(f"\nProcessing text into real local embeddings...")
    chunk_embeddings = process_text_to_embeddings(text, embeddings)
    
    if not chunk_embeddings:
        print("No embeddings were generated successfully.")
        return
    
    # Calculate similarities between chunks
    calculate_similarities(chunk_embeddings)
    
    # Summary
    print(f"\n" + "=" * 70)
    print("REAL LOCAL EMBEDDING ANALYSIS")
    print("=" * 70)
    print(f"Successfully processed {len(chunk_embeddings)} text chunks")
    print(f"Each embedding has {chunk_embeddings[0]['embedding_length']} dimensions")
    
    # Show embedding statistics
    all_embeddings = [chunk['embedding'] for chunk in chunk_embeddings]
    all_values = [val for emb in all_embeddings for val in emb]
    print(f"Embedding value range: {min(all_values):.6f} to {max(all_values):.6f}")
    
    # Calculate average processing time
    avg_time = sum(chunk['processing_time'] for chunk in chunk_embeddings) / len(chunk_embeddings)
    print(f"Average processing time: {avg_time:.4f} seconds")
    
    print(f"\nLangChain Integration:")
    print(f"  - Using langchain_community.embeddings.HuggingFaceEmbeddings")
    print(f"  - Using langchain.text_splitter.RecursiveCharacterTextSplitter")
    print(f"  - Local model: sentence-transformers/all-MiniLM-L6-v2")
    print(f"  - No API calls required")
    print(f"  - Completely offline and private")
    
    print(f"\nThese are REAL embeddings with semantic meaning!")
    print(f"They can now be used for:")
    print("   - Semantic search across documents")
    print("   - Document similarity matching")
    print("   - Question answering systems")
    print("   - Vector database storage and retrieval")
    print("   - Building recommendation systems")
    print("   - Creating intelligent chatbots")
    print("   - All without any external API calls!")

if __name__ == "__main__":
    main()
