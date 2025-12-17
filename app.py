import streamlit as st
from workflow import MultiAgentResearchWorkflow
import os
from dotenv import load_dotenv

load_dotenv()

# ADD THIS CHECK:
if not os.getenv("GROQ_API_KEY") or not os.getenv("TAVILY_API_KEY"):
    st.error("⚠️ API Keys Missing! Set them in .env file")
    st.stop()


st.set_page_config(page_title="Multi-Agent Research Assistant", page_icon="🔬")

st.title("🔬 Multi-Agent Research Assistant")
st.markdown("*Powered by LangGraph + Tavily + llama-3.1-70b-versatile*")

# Initialize workflow
if "workflow" not in st.session_state:
    st.session_state.workflow = MultiAgentResearchWorkflow()

# User input
query = st.text_input(
    "Enter your research question:",
    placeholder="e.g., What are the latest developments in quantum computing?"
)

if st.button("🔍 Research", type="primary"):
    if query:
        with st.spinner("🤖 Agents are researching..."):
            result = st.session_state.workflow.run(query)
            
            if "error" in result:
                st.error(f"❌ {result['error']}")
            else:
                # Display executive summary
                st.markdown("## 📋 Executive Summary")
                st.markdown(result["executive_summary"])
                
                # Display sources
                st.markdown("## 🔗 Sources")
                for i, source in enumerate(result["sources"], 1):
                    st.markdown(f"{i}. [{source['title']}]({source['url']}) (Score: {source.get('score', 'N/A')})")
                
                # Metadata
                with st.expander("🔧 Technical Details"):
                    st.write(f"**Timestamp:** {result['timestamp']}")
                    st.write(f"**Sources Found:** {len(result['sources'])}")
                    st.code(result['research_context'][:500] + "...")
    else:
        st.warning("Please enter a research question")

# Sidebar with info
with st.sidebar:
    st.markdown("### Features Demonstrated")
    st.markdown("""
    ✅ **Multi-Agent Collaboration**
    - Research Agent (web search)
    - Summary Agent (synthesis)
    
    ✅ **Advanced Capabilities**
    - RAG (ChromaDB memory)
    - Tool Calling (Tavily API)
    - LangGraph orchestration
    
    ✅ **Safety Controls**
    - Input validation
    - Prompt injection blocking
    - Source filtering
    """)
