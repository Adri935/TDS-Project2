import os
import logging
from openai import OpenAI

logger = logging.getLogger(__name__)

class LLMTools:
    def __init__(self):
        self.api_key = os.getenv("AIPROXY_TOKEN")
        self.base_url = "https://aipipe.org/openrouter/v1"
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def ask_llm(self, prompt: str, model: str = "openai/gpt-4o-mini") -> str:
        """
        Ask a question to an LLM. Use this only for complicated sub-tasks like embeddings.
        
        Args:
            prompt (str): The prompt to send to the LLM.
            model (str): The model to use. Defaults to "openai/gpt-4o-mini".
            
        Returns:
            str: The response from the LLM.
        """
        try:
            logger.info(f"Asking LLM ({model})...")
            response = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            return f"Error calling LLM: {str(e)}"
