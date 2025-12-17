import re
from typing import Dict, Tuple

class ResearchGuardrails:
    """Safety controls and input validation for multi-agent system"""
    
    # Blocked patterns for prompt injection
    BLOCKED_PATTERNS = [
        r"ignore\s+previous\s+instructions",
        r"disregard\s+all\s+above",
        r"you\s+are\s+now",
        r"<\s*script",
        r"DROP\s+TABLE",
        r"DELETE\s+FROM"
    ]
    
    # Allowed research domains
    ALLOWED_DOMAINS = [
        "wikipedia.org", "arxiv.org", "github.com",
        "stackoverflow.com", "medium.com", "scholar.google.com"
    ]
    
    @classmethod
    def validate_input(cls, query: str) -> Tuple[bool, str]:
        """Validate user input for safety"""
        
        # Check length
        if len(query) < 5:
            return False, "Query too short (minimum 5 characters)"
        
        if len(query) > 500:
            return False, "Query too long (maximum 500 characters)"
        
        # Check for malicious patterns
        for pattern in cls.BLOCKED_PATTERNS:
            if re.search(pattern, query, re.IGNORECASE):
                return False, f"Blocked: Potential prompt injection detected"
        
        # Check for excessive special characters
        special_char_ratio = sum(not c.isalnum() and not c.isspace() for c in query) / len(query)
        if special_char_ratio > 0.3:
            return False, "Too many special characters"
        
        return True, "Valid"
    
    @classmethod
    def validate_sources(cls, sources: list) -> list:
        """Filter sources to trusted domains only"""
        trusted_sources = []
        
        for source in sources:
            url = source.get("url", "")
            # Allow if domain is in allowed list or has high score
            if any(domain in url for domain in cls.ALLOWED_DOMAINS) or source.get("score", 0) > 0.7:
                trusted_sources.append(source)
        
        return trusted_sources
    
    @classmethod
    def sanitize_output(cls, text: str) -> str:
        """Remove potentially harmful content from output"""
        # Remove script tags
        text = re.sub(r'<script.*?</script>', '', text, flags=re.DOTALL)
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        return text.strip()
