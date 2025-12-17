from langgraph.graph import StateGraph, END
from agents import ResearchAgent, SummaryAgent, ResearchState
from guardrails import ResearchGuardrails
from langchain_core.messages import HumanMessage
from typing import Dict  # ✅ ADD THIS

class MultiAgentResearchWorkflow:
    """Orchestrates research and summary agents using LangGraph"""
    
    def __init__(self):
        self.research_agent = ResearchAgent()
        self.summary_agent = SummaryAgent()
        self.guardrails = ResearchGuardrails()
        
        # Build the graph
        self.workflow = self._build_graph()
        self.app = self.workflow.compile()
    
    def _build_graph(self) -> StateGraph:
        """Construct the multi-agent workflow graph"""
        
        workflow = StateGraph(ResearchState)
        
        # Add agent nodes
        workflow.add_node("research", self.research_agent)
        workflow.add_node("summary", self.summary_agent)
        
        # Define edges: START → research → summary → END
        workflow.set_entry_point("research")
        workflow.add_edge("research", "summary")
        workflow.add_edge("summary", END)
        
        return workflow
    
    def run(self, query: str) -> Dict:
        """Execute the multi-agent research workflow with guardrails"""
        
        # Step 1: Input validation
        is_valid, message = self.guardrails.validate_input(query)
        if not is_valid:
            return {
                "success": False,  # ✅ ADD THIS
                "error": message,
                "executive_summary": None,
                "sources": []
            }
        
        # Step 2: Initialize state
        initial_state = {
            "messages": [HumanMessage(content=query)],
            "research_query": query,
            "search_results": [],
            "research_context": "",
            "executive_summary": "",
            "sources": [],
            "timestamp": ""
        }
        
        # Step 3: Execute workflow with error handling
        print(f"\n🚀 Starting multi-agent research for: '{query}'\n")
        
        try:  # ✅ ADD ERROR HANDLING
            final_state = self.app.invoke(initial_state)
        except Exception as e:
            return {
                "success": False,
                "error": f"Workflow error: {str(e)}",
                "executive_summary": None,
                "sources": []
            }
        
        # Step 4: Apply output guardrails
        sanitized_summary = self.guardrails.sanitize_output(
            final_state.get("executive_summary", "")  # ✅ USE .get() for safety
        )
        
        validated_sources = self.guardrails.validate_sources(
            final_state.get("sources", [])
        )
        
        return {
            "success": True,  # ✅ ADD THIS
            "query": query,
            "executive_summary": sanitized_summary,
            "sources": validated_sources,
            "timestamp": final_state.get("timestamp"),
            "research_context": final_state.get("research_context", "")
        }
