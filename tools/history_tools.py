from typing import List, Dict
from history import HistoryManager

class HistoryTools:
    """Tools for accessing quiz history."""

    def __init__(self, db_path: str = "quiz_history.db"):
        self.history_manager = HistoryManager(db_path)

    def search_history(self, query: str) -> str:
        """
        Search previous quiz questions and answers for a given query.
        Use this if the current task seems related to a previous one or if you need to recall past information.
        
        Args:
            query: The url of the question to search for.
            
        Returns:
            A JSON string containing the matching history entries.
        """
        results = self.history_manager.search_history(query)
        if not results:
            return "No relevant history found."
        
        # Format for the agent
        formatted_results = []
        for r in results:
            formatted_results.append(f"Q: {r['question']}\nA: {r['answer']}\nReasoning: {r['reasoning']}")
            
        return "\n---\n".join(formatted_results)

    def get_recent_history(self, limit: int = 5) -> str:
        """
        Get the most recent quiz questions and answers.
        
        Args:
            limit: Number of entries to retrieve (default 5).
            
        Returns:
            A JSON string containing the recent history entries.
        """
        results = self.history_manager.get_recent_history(limit)
        if not results:
            return "No history found."

        formatted_results = []
        for r in results:
            formatted_results.append(f"Q: {r['question']}\nA: {r['answer']}\nReasoning: {r['reasoning']}")
            
        return "\n---\n".join(formatted_results)
