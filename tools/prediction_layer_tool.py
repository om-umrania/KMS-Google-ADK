"""
Simple Prediction Layer Tool for KMS-Google-ADK MVP
Basic query classification and retrieval planning.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class RetrievalPlan:
    """Simple retrieval plan."""
    query_type: str
    strategy: str
    top_k: int
    filters: Dict[str, Any]


class PredictionLayerTool:
    """Simple tool for query analysis and retrieval planning."""
    
    def __init__(self):
        """Initialize the prediction layer tool."""
        pass
    
    def plan_query(self, query: str, context: Optional[Dict[str, Any]] = None) -> RetrievalPlan:
        """
        Analyze a query and create a simple retrieval plan.
        
        Args:
            query: User query string
            context: Optional context information
            
        Returns:
            RetrievalPlan object
        """
        query_lower = query.lower()
        
        # Simple query classification
        if any(word in query_lower for word in ["compare", "vs", "versus", "difference"]):
            query_type = "compare"
            strategy = "hybrid"
            top_k = 10
        elif any(word in query_lower for word in ["related", "similar", "connected"]):
            query_type = "explore"
            strategy = "graph_traversal"
            top_k = 15
        elif any(word in query_lower for word in ["what is", "define", "meaning"]):
            query_type = "lookup"
            strategy = "semantic_search"
            top_k = 5
        else:
            query_type = "general"
            strategy = "semantic_search"
            top_k = 8
        
        # Extract simple filters
        filters = {}
        if "tag:" in query_lower:
            # Extract tags after "tag:"
            parts = query_lower.split("tag:")
            if len(parts) > 1:
                tags = [tag.strip() for tag in parts[1].split()[:3]]  # Max 3 tags
                filters["tags"] = tags
        
        return RetrievalPlan(
            query_type=query_type,
            strategy=strategy,
            top_k=top_k,
            filters=filters
        )
    
    def rerank_candidates(
        self, 
        candidates: List[Dict[str, Any]], 
        query: str
    ) -> List[Dict[str, Any]]:
        """
        Simple reranking of candidates.
        
        Args:
            candidates: List of candidate results
            query: Original query
            
        Returns:
            List of reranked candidates
        """
        query_words = set(query.lower().split())
        
        # Convert all candidates to dictionaries with rerank scores
        result_list = []
        for candidate in candidates:
            # Extract data from different object types
            if hasattr(candidate, 'metadata'):
                # SearchResult object with metadata
                title = candidate.metadata.get('title', '').lower()
                content = getattr(candidate, 'snippet', '').lower()
                original_score = getattr(candidate, 'score', 0)
            elif hasattr(candidate, 'title'):
                # SearchResult object without metadata
                title = getattr(candidate, 'title', '').lower()
                content = getattr(candidate, 'content', '').lower()
                original_score = getattr(candidate, 'score', 0)
            else:
                # Dictionary object
                title = candidate.get("title", "").lower()
                content = candidate.get("content", "").lower()
                original_score = candidate.get("score", 0)
            
            # Count word matches
            title_matches = sum(1 for word in query_words if word in title)
            content_matches = sum(1 for word in query_words if word in content)
            
            # Calculate rerank score
            rerank_score = (
                original_score * 0.7 +  # Original score
                title_matches * 0.2 +  # Title matches
                content_matches * 0.1   # Content matches
            )
            
            # Create result dictionary
            if hasattr(candidate, 'metadata'):
                result_dict = {
                    "note_id": getattr(candidate, 'note_id', ''),
                    "path": getattr(candidate, 'path', ''),
                    "title": candidate.metadata.get('title', ''),
                    "content": getattr(candidate, 'snippet', ''),
                    "score": original_score,
                    "rerank_score": rerank_score,
                    "metadata": getattr(candidate, 'metadata', {})
                }
            elif hasattr(candidate, 'title'):
                result_dict = {
                    "note_id": getattr(candidate, 'note_id', ''),
                    "path": getattr(candidate, 'path', ''),
                    "title": getattr(candidate, 'title', ''),
                    "content": getattr(candidate, 'content', ''),
                    "score": original_score,
                    "rerank_score": rerank_score,
                    "metadata": {}
                }
            else:
                result_dict = dict(candidate)
                result_dict["rerank_score"] = rerank_score
            
            result_list.append(result_dict)
        
        # Sort by rerank score
        return sorted(result_list, key=lambda x: x.get("rerank_score", 0), reverse=True)
