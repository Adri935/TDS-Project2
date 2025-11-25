"""Custom Pydantic-based AI Agent for quiz solving using Agno Framework."""
import asyncio
import logging
import os
from typing import Optional, Dict, Any
from urllib.parse import urljoin
import requests
import json

from playwright.async_api import async_playwright, Page, Browser, BrowserContext
from agno.agent import Agent
from agno.models.openai import OpenAIChat

from models import QuizState, TaskResult
from sandbox import Sandbox
from tools.agno_tools import SandboxTools, ScrapingTools, TranscriptionTools
from tools.scraping import ScrapingTool

logger = logging.getLogger(__name__)

class QuizAgent:
    """
    Quiz Agent powered by Agno Framework.
    Uses Agno for reasoning and tool execution (code execution).
    """
    
    def __init__(self):
        """Initialize the agent with Agno, sandbox, and tools."""
        self.sandbox = Sandbox()
        self.sandbox_tools = SandboxTools(self.sandbox)
        
        # Browser-related attributes (initialized in start())
        self.browser: Optional[Browser] = None
        self.context: Optional[BrowserContext] = None
        self.page: Optional[Page] = None
        self.scraping_tool: Optional[ScrapingTool] = None
        self.scraping_tools: Optional[ScrapingTools] = None
        self.transcription_tools: Optional[TranscriptionTools] = None
        
        # Initialize Agno Agent (will be fully set up in start() when loop is available)
        self.agno_agent = None

    async def start(self):
        """Initialize browser and tools that require it."""
        self.playwright = await async_playwright().start()
        self.browser = await self.playwright.chromium.launch(headless=True)
        self.context = await self.browser.new_context()
        self.page = await self.context.new_page()
        
        # Initialize Agno tools
        self.scraping_tool = ScrapingTool(self.page)
        self.scraping_tools = ScrapingTools()
        self.transcription_tools = TranscriptionTools()
        
        # Initialize Agno Agent
        api_key = os.getenv("AIPROXY_TOKEN")
        model = OpenAIChat(
            id="google/gemini-2.0-flash-lite-001",
            base_url="https://aipipe.org/openrouter/v1",
            api_key=api_key,
        )
        
        self.agno_agent = Agent(
            model=model,
            description="You are an expert quiz solver. You can analyze data, run python code, and find answers.",
            tools=[self.sandbox_tools.execute_python, self.scraping_tools.scrape_page, self.transcription_tools.transcribe_audio],
            # output_schema=TaskResult,  <-- REMOVED to allow ReAct loop
            instructions="""
            You are a quiz solver agent.
            
            **GOAL**
            Solve the task on the current page.
            
            **TOOLS**
            - `scrape_page(url)`: Scrape a web page to extract text, links, and audio sources. REQUIRED for finding hidden answers on linked pages.
            - `transcribe_audio(url)`: Transcribe audio from a URL. REQUIRED if the page contains an audio file.
            - `execute_python(code)`: Run Python code in the sandbox. Useful for data analysis, math, or processing CSVs.
            
            **STRATEGY**
            1. **Analyze**: Read the content to understand the problem.
            2. **Hidden Info**: If the task requires finding hidden info or checking another page, **YOU MUST use `scrape_page(url)`** on the relevant link. Do not guess.
            3. **Audio**: If there is an audio file, **YOU MUST use `transcribe_audio(url)`** to get the text instructions.
            4. **Data Analysis**: If the task requires math or processing data (like a CSV), use `execute_python` to write a script.
               - You can use `requests` to download files.
               - You can use `pandas` and `numpy`.
               - **CRITICAL**: If the CSV is just a list of numbers, use `pd.read_csv(..., header=None)` so you don't lose the first row.
               - **CRITICAL**: Do NOT print the entire dataframe. It will be truncated. Calculate the answer IN PYTHON and print ONLY the result.
            5. **Direct Answer**: If the answer is directly in the text, just provide it.
            
            **OUTPUT**
            When you have the final answer, return a JSON object with the following structure:
            {
                "answer": "the answer string",
                "submit_url": "the submission url",
                "reasoning": "brief explanation"
            }
            """,
            markdown=True,
            debug_mode=True,
        )
    
    async def stop(self):
        """Clean up browser resources."""
        if self.context:
            await self.context.close()
        if self.browser:
            await self.browser.close()
        if hasattr(self, 'playwright'):
            await self.playwright.stop()
    
    async def solve_quiz(
        self,
        start_url: str,
        email: str,
        secret: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Solve a quiz starting from the given URL.
        """
        state = QuizState(
            current_url=start_url,
            email=email,
            secret=secret
        )
        
        try:
            await self.start()
            
            while state.current_url:
                logger.info(f"Solving question at: {state.current_url}")
                
                # Navigate
                try:
                    await self.page.goto(state.current_url, timeout=60000)
                    await self.page.wait_for_load_state("networkidle")
                except Exception as e:
                    logger.error(f"Failed to load page: {e}")
                    return {"status": "error", "detail": str(e)}
                
                # Solve
                try:
                    next_url = await self.solve_single_question(state)
                    
                    if next_url:
                        state.current_url = next_url
                        state.attempts = 0
                    else:
                        logger.info("No next URL. Quiz completed.")
                        break
                        
                except Exception as e:
                    logger.error(f"Error solving question: {e}")
                    return {"status": "error", "detail": str(e)}
            
            return {"status": "completed", "detail": "Quiz completed successfully"}
            
        except Exception as e:
            logger.error(f"Quiz solving error: {e}")
            return {"status": "error", "detail": str(e)}
        finally:
            await self.stop()
    
    async def solve_single_question(self, state: QuizState) -> Optional[str]:
        """Solve a single question using Agno Agent."""
        import re
        
        for attempt in range(state.max_attempts):
            state.attempts = attempt + 1
            logger.info(f"Attempt {attempt + 1}/{state.max_attempts}")
            
            try:
                # Scrape
                scrape_result = await self.scraping_tool.execute(url=state.current_url)
                if not scrape_result.success:
                    logger.error(f"Scraping failed: {scrape_result.error}")
                    continue
                
                page_data = scrape_result.data
                
                # Native Audio
                audio_url = None
                if page_data["audio_sources"]:
                    audio_url = page_data["audio_sources"][0]
                    logger.info(f"Found audio: {audio_url}")
                
                # Build Prompt
                prompt = self._build_prompt(page_data)
                
                # Call Agno Agent
                logger.info("Invoking Agno Agent...")
                
                # Run agent (sync)
                response = await asyncio.to_thread(
                    self.agno_agent.run,
                    prompt
                )
                
                # Parse response manually since we removed output_schema
                response_text = response.content
                logger.info(f"Agno Result: {response_text}")
                
                if not response_text:
                    continue
                
                # Extract JSON from response
                json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
                if not json_match:
                    logger.error("No JSON found in agent response")
                    state.last_error = "No JSON found in response"
                    continue
                
                try:
                    result_data = json.loads(json_match.group(0))
                except json.JSONDecodeError:
                    logger.error("Failed to parse JSON from agent response")
                    state.last_error = "Invalid JSON in response"
                    continue
                
                # Submit
                submit_url = result_data.get("submit_url")
                if submit_url and not submit_url.startswith("http"):
                    submit_url = urljoin(state.current_url, submit_url)
                
                answer = result_data.get("answer")
                if not answer:
                    logger.error("No answer provided by agent")
                    state.last_error = "No answer provided"
                    continue
                    
                # Submit directly
                return await self._submit_answer(
                    answer=answer,
                    submit_url=submit_url,
                    state=state,
                    payload_key=result_data.get("payload_key", "answer")
                )
                
            except Exception as e:
                logger.error(f"Agno Agent failed: {e}")
                state.last_error = str(e)
        
        return None

    async def _submit_answer(self, answer, submit_url, state, payload_key="answer"):
        """Submit answer to server."""
        if not submit_url:
            return None
            
        payload = {
            payload_key: answer,
            "email": state.email,
            "secret": state.secret,
            "url": state.current_url
        }
        
        logger.info(f"Submitting to {submit_url}: {payload}")
        try:
            response = requests.post(submit_url, json=payload, timeout=30)
            logger.info(f"Response: {response.status_code} - {response.text}")
            
            # Handle "Missing field answer" error by retrying with "answer" key
            if response.status_code == 400 and "Missing field answer" in response.text and payload_key != "answer":
                logger.warning(f"Submission failed with key '{payload_key}'. Retrying with 'answer' key.")
                payload[ "answer"] = payload.pop(payload_key)
                response = requests.post(submit_url, json=payload, timeout=30)
                logger.info(f"Retry Response: {response.status_code} - {response.text}")

            if response.status_code == 200:
                res = response.json()
                if res.get("correct"):
                    logger.info("Correct!")
                    if res.get("url"):
                        return res.get("url")
                else:
                    logger.warning(f"Wrong answer: {res.get('reason')}")
                    if res.get("url") and state.attempts >= state.max_attempts:
                        return res.get("url")
                    else:
                        # state.attempts += 1
                        state.last_error = res.get("reason", "Wrong answer")
                        return None
            return None
        except Exception as e:
            logger.error(f"Submission error: {e}")
            return None

    def _build_prompt(self, page_data):
        links_str = "\n".join([f"- [{l['text']}]({l['href']})" for l in page_data['links']])
        audio_msg = ""
        if page_data['audio_sources']:
             audio_msg = f"\nAUDIO URL: {page_data['audio_sources'][0]}\n(Use `transcribe_audio` on this URL to get the instructions)"
        
        return f"""
        Current Page URL: {page_data['url']}
        
        Page Content:
        ---
        {page_data['text']}
        ---
        
        Links:
        {links_str}
        {audio_msg}
        
        Your goal is to solve the task on this page.
        
        GUIDELINES:
        1. **Analyze**: Read the content to understand the problem.
        2. **Tools**: You have tools for:
           - `scrape_page(url)`: Scraping web pages (REQUIRED for hidden answers).
           - `execute_python(code)`: Executing Python code for data analysis/math.
           - `transcribe_audio(audio_url)`: Transcribing audio from a given URL.
        
        3. **Strategy**:
           - If the task requires finding hidden info, **scrape the linked page** using `scrape_page`.
           - If the task involves audio, **transcribe it** using `transcribe_audio`.
           - If the task requires math or data analysis (e.g. CSV), use `execute_python` to write a script.
           - If the task is simple, you can solve it directly.
        
        4. **Output**:
           - Return ONLY a JSON object with the answer.
        """
