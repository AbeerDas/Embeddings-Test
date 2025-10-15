# Embeddings-Test Project

**Team Project:** Multi-team collaboration for text embedding and semantic search application

## Project Overview

This repository contains the complete implementation for a text embedding and semantic search system, developed by three specialized teams:

- **Frontend Team:** Adila, Muhammad - React application with Tailwind CSS
- **Backend Team:** Pratham, Maher - Python API with Heroku deployment  
- **Data Team:** Jaedon, Abeer - Text extraction and embedding generation

## Data Team: Text Embedding Proof of Concept

**Team Members:** Jaedon and Abeer  
**Focus:** Understanding text extraction and embedding generation for semantic search capabilities

### Project Overview

This repository contains the data team's proof of concept for text extraction and embedding generation. We demonstrate how to:

1. **Extract text** from various file formats (txt, pdf)
2. **Convert text into embeddings** (numerical vectors) using LangChain and OpenAI
3. **Process text in chunks** for efficient embedding generation
4. **Understand the pipeline** from raw text to searchable vectors

### Quick Start

#### Prerequisites

- Python 3.8 or higher
- OpenAI API key ([Get one here](https://platform.openai.com/api-keys))

#### Installation

1. **Clone and navigate to the data-team directory:**
   ```bash
   cd data-team
   ```

2. **Create and activate virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up your OpenAI API key:**
   ```bash
   export OPENAI_API_KEY="your_api_key_here"
   ```
   
   Or create a `.env` file (copy from `env_example.txt`):
   ```bash
   cp env_example.txt .env
   # Edit .env with your actual API key
   ```

### Project Structure

```
data-team/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── embeddings_demo.py           # Basic embedding demonstration
├── text_extraction_demo.py      # Full pipeline with file extraction
├── env_example.txt              # Environment variables template
└── venv/                        # Virtual environment (created after setup)
```

### Demo Scripts

#### 1. Basic Embeddings Demo

**File:** `embeddings_demo.py` (requires API key), `embeddings_demo_offline.py` (no API required), or `embeddings_demo_hybrid.py` (attempts real API, falls back to mock)

Shows how to convert simple text strings into embedding vectors.

```bash
# With API key (real embeddings)
python embeddings_demo.py

# Without API key (mock embeddings for demonstration)
python embeddings_demo_offline.py

# Hybrid version (attempts real API, graceful fallback)
python embeddings_demo_hybrid.py
```

**What it does:**
- Takes example text sentences
- Converts each into a numerical vector using OpenAI embeddings
- Shows the vector dimensions and sample values
- Demonstrates the concept of semantic representation

**Sample Output:**
```
Data Team: Text Embedding Demo
==================================================

Initializing OpenAI embeddings model...

Processing 4 example texts...
--------------------------------------------------

1. Original Text:
   'Waterloo is a top engineering university in Canada.'

   Embedding Vector (first 10 values):
   [0.012, -0.232, 0.489, ...]
   Vector length: 1536
```

#### 2. Text Extraction & Embedding Demo

**File:** `text_extraction_demo.py` (requires API key), `text_extraction_demo_offline.py` (no API required), or `text_extraction_demo_hybrid.py` (attempts real API, falls back to mock)

Complete pipeline from file input to embedding generation.

```bash
# With API key (real embeddings)
python text_extraction_demo.py

# Without API key (mock embeddings for demonstration)
python text_extraction_demo_offline.py

# Hybrid version (attempts real API, graceful fallback)
python text_extraction_demo_hybrid.py
```

**What it does:**
- Creates a sample text document
- Extracts text from the file
- Splits text into manageable chunks
- Generates embeddings for each chunk
- Shows the complete data processing pipeline

**Features:**
- Text file extraction
- PDF file extraction (with PyPDF2)
- Text chunking for large documents
- Batch embedding generation
- Error handling and validation

### Understanding Embeddings

#### What are Embeddings?

Embeddings are numerical representations of text that capture semantic meaning. They allow us to:

- **Compare text similarity** mathematically
- **Search documents** by meaning, not just keywords
- **Build recommendation systems** based on content similarity
- **Enable semantic search** in databases

#### How Our Implementation Works

1. **Text Input:** Raw text from files or user input
2. **Preprocessing:** Clean and chunk text for optimal processing
3. **Embedding Generation:** Use OpenAI's embedding model to convert text to vectors
4. **Vector Storage:** Store embeddings for later retrieval and comparison

#### Technical Details

- **Model:** OpenAI's `text-embedding-ada-002`
- **Vector Dimensions:** 1536
- **Chunk Size:** 500 characters (configurable)
- **Overlap:** 50 characters between chunks

### Meeting Deliverables

#### Completed

1. **Basic embedding generation** - Convert text to vectors
2. **Text extraction from files** - Handle txt and pdf formats
3. **Chunking strategy** - Process large documents efficiently
4. **Error handling** - Robust pipeline with proper error management
5. **Documentation** - Clear setup and usage instructions

#### Next Steps (Post-Meeting)

1. **Vector Database Integration** - Store embeddings in Pinecone/Chroma
2. **Backend API Connection** - Connect to Pratham and Maher's endpoints
3. **Frontend Integration** - Connect to Adila and Muhammad's React app
4. **Production Pipeline** - Scale for real user data

### Development Notes

#### Key Dependencies

- **LangChain:** Framework for LLM applications and embeddings
- **OpenAI:** Embedding model provider
- **PyPDF2:** PDF text extraction
- **python-dotenv:** Environment variable management

#### Performance Considerations

- **API Rate Limits:** OpenAI has rate limits for embedding requests
- **Chunking Strategy:** Balance between context preservation and processing efficiency
- **Cost Management:** Monitor API usage for production deployment

### Team Integration

This data pipeline will integrate with:

- **Frontend Team:** Provide embedding APIs for search functionality
- **Backend Team:** Store and retrieve embeddings from database
- **Full Stack:** Enable semantic search across uploaded documents

### Support

For questions or issues:
- **Data Team Lead:** Abeer
- **Data Team Member:** Jaedon
- **Repository:** This data-team folder

---

**Status:** Ready for meeting demonstration  
**Last Updated:** Meeting preparation phase  
**Next Review:** Post-meeting integration planning
