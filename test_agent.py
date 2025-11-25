"""Simple test script for the QuizAgent."""
import asyncio
import logging
from agent import QuizAgent

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

async def test_agent():
    """Test the agent with a demo quiz URL."""
    print("=" * 60)
    print("Testing Pydantic AI Quiz Agent")
    print("=" * 60)
    
    # Use the demo URL from the project
    demo_url = "https://tds-llm-analysis.s-anand.net/demo"
    email = "test@example.com"
    
    agent = QuizAgent()
    
    try:
        result = await agent.solve_quiz(
            start_url=demo_url,
            email=email
        )
        
        print("\n" + "=" * 60)
        print("RESULT:")
        print(result)
        print("=" * 60)
        
    except Exception as e:
        print(f"\nERROR: {e}")

if __name__ == "__main__":
    asyncio.run(test_agent())
