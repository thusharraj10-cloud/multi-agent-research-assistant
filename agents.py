# 

from typing import TypedDict, Annotated, Sequence
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from tavily import TavilyClient
from langchain_core.prompts import ChatPromptTemplate
from pinecone import Pinecone
import operator
import os
from datetime import datetime

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# Initialize clients
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
# State definition for multi-agent communication
class ResearchState(TypedDict):
    """Shared state passed between agents"""
    messages: Annotated[Sequence[BaseMessage], operator.add]
    research_query: str
    search_results: list
    research_context: str
    executive_summary: str
    sources: list
    timestamp: str

# === RESEARCH AGENT ===
class ResearchAgent:
    """Agent responsible for web research using Tavily API with Pinecone RAG"""
    
    def __init__(self):
        self.tavily = tavily_client
        self.llm = llm
        
        # Initialize Pinecone with Inference API
        pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        
        # Use existing index with built-in embeddings
        self.index = pc.Index("research-memory")
        print("✅ Pinecone RAG initialized with Inference API")
    
    def __call__(self, state: ResearchState) -> ResearchState:
        """Execute research workflow with RAG"""
        query = state["research_query"]
        
        print(f"\n🔍 Research Agent: Searching for '{query}'...")
        
        # Tool Calling: Tavily web search
        try:
            search_response = self.tavily.search(
                query=query,
                max_results=5,
                include_answer=True,
                include_raw_content=False
            )
        except Exception as e:
            print(f"⚠️ Tavily API error: {e}")
            return {
                **state,
                "search_results": [],
                "research_context": f"Error: Could not complete search - {str(e)}",
                "sources": [],
                "messages": state["messages"] + [AIMessage(content="Research failed")]
            }
        
        # Extract results and sources
        search_results = search_response.get("results", [])
        sources = [
            {
                "title": r.get("title", "Untitled"),
                "url": r.get("url", ""),
                "score": r.get("score", 0)
            }
            for r in search_results
        ]
        
        # Build research context from search results
        context_parts = []
        for i, result in enumerate(search_results, 1):
            context_parts.append(
                f"**Source {i}: {result.get('title', 'N/A')}**\n"
                f"URL: {result.get('url', 'N/A')}\n"
                f"Content: {result.get('content', 'No content')}\n"
            )
        
        research_context = "\n\n".join(context_parts)
        
        # RAG: Store in Pinecone vector database (embeddings handled automatically by Inference API)
        if research_context and search_results:
            try:
                # Store each source separately for better retrieval
                vectors = []
                for i, result in enumerate(search_results):
                    vectors.append({
                        "id": f"research_{datetime.now().timestamp()}_{i}",
                        "values": result.get('content', ''),  # Pinecone embeds automatically
                        "metadata": {
                            "query": query,
                            "title": result.get('title', ''),
                            "url": result.get('url', ''),
                            "timestamp": datetime.now().isoformat(),
                            "source_index": i
                        }
                    })
                
                self.index.upsert(vectors=vectors)
                print(f"✅ Stored {len(vectors)} documents in Pinecone with built-in embeddings")
            except Exception as e:
                print(f"⚠️ Pinecone storage error: {e}")
        
        # LLM enhancement: Synthesize findings with context retrieval
        if search_results:
            # Try to retrieve related past research from Pinecone
            try:
                query_results = self.index.query(
                    vector=query,  # Pinecone embeds the query automatically
                    top_k=3,
                    include_metadata=True
                )
                
                past_context = ""
                if query_results.get('matches'):
                    past_context = "\n\nRelated past research:\n"
                    for match in query_results['matches']:
                        past_context += f"- {match['metadata'].get('title', 'N/A')}\n"
                    print(f"✅ Retrieved {len(query_results['matches'])} related documents from memory")
            except Exception as e:
                print(f"⚠️ Pinecone retrieval info: {e}")
                past_context = ""
            
            enhancement_prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a research analyst. Synthesize search results into a structured research summary with key findings, trends, and insights."),
                ("user", f"Query: {query}\n\nCurrent Search Results:\n{research_context}{past_context}\n\nProvide a comprehensive analysis:")
            ])
            
            try:
                enhanced_analysis = self.llm.invoke(
                    enhancement_prompt.format_messages()
                ).content
            except Exception as e:
                print(f"⚠️ LLM error: {e}")
                enhanced_analysis = research_context
        else:
            enhanced_analysis = "No search results found."
        
        print(f"✅ Research Agent: Found {len(search_results)} sources")
        
        return {
            **state,
            "search_results": search_results,
            "research_context": enhanced_analysis,
            "sources": sources,
            "messages": state["messages"] + [
                AIMessage(content=f"Research completed: {len(search_results)} sources analyzed with RAG memory")
            ]
        }

# === SUMMARY AGENT ===
class SummaryAgent:
    """Agent responsible for creating executive summaries"""
    
    def __init__(self):
        self.llm = llm
    
    def __call__(self, state: ResearchState) -> ResearchState:
        """Generate executive summary from research findings"""
        
        print("\n📝 Summary Agent: Creating executive summary...")
        
        # Build comprehensive summary prompt
        summary_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an executive report writer. Create a concise, professional executive summary.

**Required Structure:**
1. **Executive Overview** (2-3 sentences summarizing the key topic)
2. **Key Findings** (3-5 bullet points with the most important discoveries)
3. **Analysis & Implications** (2-3 sentences on significance and impact)
4. **Sources Referenced** (numbered list with titles and URLs)

Guidelines:
- Keep total length under 400 words
- Be factual and citation-based
- Use professional business language
- Highlight actionable insights"""),
            ("user", f"""**Research Query:** {state['research_query']}

**Research Findings:**
{state['research_context']}

**Available Sources:**
{self._format_sources(state['sources'])}

Generate the executive summary now:""")
        ])
        
        try:
            summary_response = self.llm.invoke(
                summary_prompt.format_messages()
            )
            executive_summary = summary_response.content
        except Exception as e:
            print(f"⚠️ Summary generation error: {e}")
            executive_summary = f"**Error generating summary:** {str(e)}\n\n**Raw findings:**\n{state['research_context'][:500]}..."
        
        print(f"✅ Summary Agent: Generated {len(executive_summary)} character summary")
        
        return {
            **state,
            "executive_summary": executive_summary,
            "timestamp": datetime.now().isoformat(),
            "messages": state["messages"] + [
                AIMessage(content="Executive summary created successfully")
            ]
        }
    
    def _format_sources(self, sources: list) -> str:
        """Format sources for citation"""
        if not sources:
            return "No sources available"
        
        formatted = []
        for i, s in enumerate(sources, 1):
            formatted.append(f"{i}. {s['title']} - {s['url']} (Relevance: {s.get('score', 'N/A')})")
        
        return "\n".join(formatted)
