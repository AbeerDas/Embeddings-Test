#!/usr/bin/env python3
"""
Data Team: Local Text Embedding Demo (No API Calls Required)
==========================================================

This script demonstrates real text embedding generation using local models.
Uses sentence-transformers through LangChain - no API calls, no quotas, completely local.

Author: Abeer (Data Team)
"""

import os
import time
from pathlib import Path
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def load_sample_texts(file_path="../samples/sample_texts.txt"):
    """Load sample texts from file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            texts = [line.strip() for line in file if line.strip()]
        return texts
    except FileNotFoundError:
        print(f"Error: {file_path} not found. Please create the file with sample texts.")
        return []
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return []

def main():
    """Main function to demonstrate real local text embedding generation."""
    
    print("Data Team: Local Text Embedding Demo")
    print("=" * 60)
    print("Using local sentence-transformers model - NO API CALLS!")
    print("=" * 60)
    
    # Load sample texts
    print("\nLoading sample texts from file...")
    sample_texts = load_sample_texts()
    
    if not sample_texts:
        print("No sample texts found. Please check samples/sample_texts.txt file.")
        return
    
    print(f"Found {len(sample_texts)} sample texts")
    
    # Initialize local embeddings model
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
    
    print(f"\nProcessing {len(sample_texts)} texts with local model...")
    print("-" * 60)
    
    all_embeddings = []
    
    for i, text in enumerate(sample_texts, 1):
        print(f"\n{i}. Processing: '{text}'")
        
        try:
            # Generate real embedding using local model
            print("   Generating embedding with local model...")
            start_time = time.time()
            
            vector = embeddings.embed_query(text)
            
            end_time = time.time()
            processing_time = end_time - start_time
            
            print(f"   Embedding generated in {processing_time:.4f} seconds")
            print(f"   Embedding Vector (first 10 values):")
            print(f"   {[round(x, 6) for x in vector[:10]]}")
            print(f"   Vector length: {len(vector)}")
            print(f"   Vector type: {type(vector[0])}")
            
            # Store for analysis
            all_embeddings.append({
                'text': text,
                'embedding': vector,
                'processing_time': processing_time
            })
            
        except Exception as e:
            print(f"   Error generating embedding: {e}")
            continue
    
    # Summary and analysis
    print("\n" + "=" * 60)
    print("REAL LOCAL EMBEDDING ANALYSIS")
    print("=" * 60)
    
    if all_embeddings:
        print(f"Successfully generated {len(all_embeddings)} REAL embeddings")
        
        # Calculate average processing time
        avg_time = sum(emb['processing_time'] for emb in all_embeddings) / len(all_embeddings)
        print(f"Average processing time: {avg_time:.4f} seconds")
        
        # Show embedding statistics
        first_embedding = all_embeddings[0]['embedding']
        print(f"Embedding dimensions: {len(first_embedding)}")
        print(f"Value range: {min(first_embedding):.6f} to {max(first_embedding):.6f}")
        
        # Demonstrate similarity calculation (if we have multiple embeddings)
        if len(all_embeddings) >= 2:
            print(f"\nSimilarity Analysis:")
            print(f"Comparing first two embeddings...")
            
            import numpy as np
            
            vec1 = np.array(all_embeddings[0]['embedding'])
            vec2 = np.array(all_embeddings[1]['embedding'])
            
            # Calculate cosine similarity
            cosine_sim = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
            print(f"Cosine similarity: {cosine_sim:.6f}")
            
            # Calculate Euclidean distance
            euclidean_dist = np.linalg.norm(vec1 - vec2)
            print(f"Euclidean distance: {euclidean_dist:.6f}")
        
        print(f"\nLangChain Integration:")
        print(f"  - Using langchain_community.embeddings.HuggingFaceEmbeddings")
        print(f"  - Local model: sentence-transformers/all-MiniLM-L6-v2")
        print(f"  - No API calls required")
        print(f"  - Completely offline and private")
        
        print(f"\nThese are REAL embeddings with semantic meaning!")
        print(f"They can be used for:")
        print(f"  - Semantic search across documents")
        print(f"  - Document similarity matching")
        print(f"  - Question answering systems")
        print(f"  - Vector database storage and retrieval")
        print(f"  - All without any external API calls!")
        
    else:
        print("No embeddings were successfully generated.")

if __name__ == "__main__":
    main()