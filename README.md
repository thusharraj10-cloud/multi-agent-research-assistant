# 🔬 Multi-Agent Research Assistant

AI-powered research assistant using LangGraph to orchestrate specialized agents for automated web research and executive summary generation.

## 🎯 Features

- **Multi-Agent System**: Research Agent + Summary Agent working collaboratively
- **Real-Time Web Search**: Tavily API integration for current information
- **RAG Memory**: Pinecone vector database for context persistence
- **Safety First**: Input validation and guardrails
- **Modern Tech Stack**: LangGraph, Groq LLM, Streamlit UI

## 🛠️ Tech Stack

- **LangGraph** - Agent orchestration
- **Groq (Llama 3.3 70B)** - LLM inference
- **Tavily API** - Web search
- **Pinecone** - Vector database (RAG)
- **Streamlit** - Web interface
- **Python 3.11+**

## 🚀 Quick Start

### Prerequisites

Get free API keys from:
- [Groq](https://console.groq.com/) - Free tier: 30 req/min
- [Tavily](https://tavily.com/) - Free tier: 1000 searches/month
- [Pinecone](https://app.pinecone.io/) - Free tier: 1 index

### Installation

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/multi-agent-research-assistant.git
cd multi-agent-research-assistant

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# Install dependencies
pip install langgraph langchain-groq tavily-python pinecone-client streamlit python-dotenv
```

### Configuration

Create `.env` file in project root:

```env
GROQ_API_KEY=your_groq_key_here
TAVILY_API_KEY=your_tavily_key_here
PINECONE_API_KEY=your_pinecone_key_here
```

### Run

```bash
streamlit run app.py
```

Open browser at `http://localhost:8501`

## 📁 Project Structure

```
├── agents.py          # Research & Summary agents
├── guardrails.py      # Safety validation
├── workflow.py        # LangGraph orchestration
├── app.py            # Streamlit UI
├── .env              # API keys (not committed)
└── README.md         # Documentation
```

## 🔄 How It Works

1. **User Query** → Input validation (guardrails)
2. **Research Agent** → Searches web (Tavily API) + Stores in vector DB (Pinecone)
3. **Summary Agent** → Generates executive summary from findings
4. **Output** → Professional report with sources

## 💡 Example Usage

**Query**: "What are the latest developments in quantum computing?"

**Output**:
- Executive overview (2-3 sentences)
- Key findings (bullet points)
- Analysis & implications
- Cited sources with URLs


## 📋 Assignment Requirements

✅ Multi-agent design & orchestration  
✅ RAG implementation (vector database)  
✅ Tool calling (Tavily API)  
✅ Multi-agent collaboration  
✅ Real-world API integration  
✅ Guardrails & safety controls  
✅ Modern agent technology (LangGraph)