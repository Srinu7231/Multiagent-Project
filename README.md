# Multi-Agent YouTube Research & Blog Generation System

A multi-agent AI application built with **CrewAI and NVIDIA AI models** that researches YouTube content and transforms the extracted information into structured, technical blog articles.

The project explores how to customize CrewAI's existing tool architecture to integrate NVIDIA embedding models without modifying the framework's internal source code.

## Overview

The application uses two specialized AI agents working together:

- **Blog Researcher:** Searches for relevant videos from a YouTube channel and gathers video-specific information.
- **Blog Writer:** Uses the research output to generate a structured and informative blog article.

NVIDIA models power both embedding generation and LLM inference, while CrewAI manages the agents, tasks, and workflow.

## Architecture

```text
                 User Topic
                     |
                     v
             Blog Researcher
                     |
                     v
           YouTube Search Tool
                     |
                     v
             NVIDIA Embeddings
                     |
                     v
           Video Content Retrieval
                     |
                     v
              Research Output
                     |
                     v
                Blog Writer
                     |
                     v
              NVIDIA LLM
                     |
                     v
             Generated Blog
```

### Technology Stack

| Component | Technology |
|---|---|
| Multi-agent orchestration | CrewAI |
| YouTube research | CrewAI YouTubeChannelSearchTool |
| Embedding model | NVIDIA Nemotron 3.5 Embed 1B |
| Chat model | NVIDIA Nemotron 3.5 Lightning 30B A3B |
| Embedding integration | Custom Python Adapter |
| NVIDIA integration | LangChain NVIDIA AI Endpoints |
| LLM integration | CrewAI LLM |
| Programming language | Python |

## Key Technical Implementation: Custom NVIDIA Embedding Adapter

### 1. The Problem

CrewAI's `YoutubeChannelSearchTool` uses embeddings as part of its retrieval functionality.

Initially, the tool attempted to use OpenAI embeddings by default, resulting in an API quota error:

```text
openai.RateLimitError: 429
insufficient_quota
```

The objective was to retain CrewAI's original YouTube search tool while replacing its default embedding implementation with NVIDIA embeddings.

Instead of rewriting the tool or modifying CrewAI's installed source code, we investigated the framework's internal implementation.

### 2. Reverse-Engineering CrewAI's Extension Point

We inspected the installed CrewAI source code to understand how its RAG embedding configuration works.

The investigation focused on:

- `RagTool` configuration parsing.
- `CustomProvider` implementation.
- `CustomEmbeddingFunction` interface.
- `build_embedder_from_provider()` factory implementation.

This revealed that CrewAI already supports custom embedding providers.

The relevant configuration structure was:

```python
{
    "provider": "custom",
    "config": {
        "embedding_callable": CustomEmbeddingClass
    }
}
```

We also discovered that the custom provider passes additional configuration parameters to the supplied embedding class.

This meant we could implement our own embedding adapter and inject it into the existing CrewAI tool.

### 3. Implementing the Adapter

We created `nvidia_embedding_adapter.py`.

The adapter inherits from CrewAI's `CustomEmbeddingFunction` and delegates embedding generation to LangChain's `NVIDIAEmbeddings`.

```python
import os

from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

from crewai.rag.embeddings.providers.custom.embedding_callable import (
    CustomEmbeddingFunction
)


class NVIDAIEmbeddingAdapter(CustomEmbeddingFunction):

    def __init__(
        self,
        model: str | None = None,
        nvidia_api_key: str | None = None,
        **kwargs
    ):

        model = model or os.getenv("EMBEDDING_MODEL")
        api_key = nvidia_api_key or os.getenv("NVIDIA_API")

        if not model:
            raise ValueError("NVIDIA embedding model is not configured")

        if not api_key:
            raise ValueError("NVIDIA API key is not configured")

        self.embedder = NVIDIAEmbeddings(
            model=model,
            nvidia_api_key=api_key
        )

    def __call__(self, input):
        return self.embedder.embed_documents(input)

    def embed_query(self, input):
        if isinstance(input, list):
            input = input[0]

        return self.embedder.embed_query(input)
```

**How it works:**

1. CrewAI invokes the custom embedding provider.
2. The adapter receives the configured NVIDIA model and API credentials.
3. `NVIDIAEmbeddings` generates document or query embeddings.
4. The resulting vectors are returned through the adapter interface.
5. CrewAI continues managing its own retrieval workflow.

### 4. Integrating the Adapter into the Original Tool

We retained `YoutubeChannelSearchTool` and supplied the custom embedding configuration.

```python
from crewai_tools import YoutubeChannelSearchTool
from nvidia_embedding_adapter import NVIDAIEmbeddingAdapter
import os

yt_channel_tool = YoutubeChannelSearchTool(
    config={
        "embedding_model": {
            "provider": "custom",
            "config": {
                "embedding_callable": NVIDAIEmbeddingAdapter,
                "model": os.getenv("EMBEDDING_MODEL"),
                "nvidia_api_key": os.getenv("NVIDIA_API")
            }
        }
    }
)
```

No changes to CrewAI's installed package source code were required.

**Key learning:** Understanding a framework's internal abstractions and extension points can allow custom integrations without forking or rewriting the framework.

## NVIDIA LLM Integration

For agent reasoning and blog generation, the project uses NVIDIA's OpenAI-compatible inference endpoint through CrewAI's own `LLM` abstraction.

```python
from crewai import LLM
import os

model = LLM(
    model=os.getenv("MODEL_NAME"),
    api_key=os.getenv("NVIDIA_API"),
    base_url="https://integrate.api.nvidia.com/v1",
    custom_openai=True,
    temperature=0.9,
    top_p=0.90,
    max_tokens=8192
)
```

This keeps embedding generation and chat inference as separate components.

- NVIDIA Embeddings: vector generation for retrieval.
- NVIDIA LLM: agent reasoning and content generation.

## Example Execution

**Research topic:** Attention Mechanism in Transformers

The Researcher identified a relevant video:

- **Channel:** DeepLearning.AI
- **Video:** Attention Mechanism in Transformers
- **URL:** https://www.youtube.com/watch?v=WS7JZ8Q3k3g

It extracted information about:

- Query, Key and Value representations.
- Scaled dot-product attention.
- Softmax and attention weights.
- Multi-head attention.
- Positional encodings.
- Transformer encoder layers.

The Blog Writer transformed the research output into a structured technical article:

**Understanding the Attention Mechanism in Transformers**

The generated article contained nine sections, mathematical equations, comparison tables, explanations, and further reading.

This demonstrates the complete multi-agent execution workflow from YouTube research to technical blog generation.

## Project Structure

```text
Multiagent_Prject/
│
├── agents.py
├── tasks.py
├── crew.py
├── tools.py
├── nvidia_embedding_adapter.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup and Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Multiagent-Project.git

cd Multiagent-Project
```

### 2. Create a Conda environment

```bash
conda create -n mul_agnt python=3.10 -y

conda activate mul_agnt
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file using `.env.example` as a template.

```env
NVIDIA_API=your_nvidia_api_key

EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-1b

MODEL_NAME=nvidia/nemotron-3.5-lightning-30b-a3b
```

Obtain an API key from the NVIDIA API catalog:

https://build.nvidia.com/

Never commit your actual `.env` file or API credentials.

### 5. Run the application

```bash
python crew.py
```

## Key Engineering Learnings

- **Framework internals:** Investigated CrewAI's RAG implementation to identify its custom embedding provider mechanism.
- **Adapter design pattern:** Built a custom adapter to bridge CrewAI's embedding interface with NVIDIA's embedding API.
- **Framework extensibility:** Integrated a different embedding provider without modifying CrewAI's original source code.
- **LLM compatibility:** Identified the difference between LangChain chat model objects and CrewAI's supported LLM abstraction.
- **Multi-agent orchestration:** Implemented a research-to-writing workflow using specialized agents.
- **Separation of concerns:** Configured embedding generation independently from LLM inference.

## Future Improvements

- Improve YouTube transcript retrieval and source attribution.
- Add automated tests for the custom embedding adapter.
- Evaluate retrieval quality and relevance.
- Implement structured logging and error handling.
- Add support for additional embedding providers and LLM endpoints.
- Save generated blog articles as Markdown files.

## Acknowledgements

- [CrewAI](https://www.crewai.com/) – Multi-agent orchestration framework.
- [NVIDIA AI](https://build.nvidia.com/) – Embedding and LLM inference.
- [LangChain](https://www.langchain.com/) – NVIDIA embedding integration.
- [DeepLearning.AI](https://www.deeplearning.ai/) – Example YouTube research content.
