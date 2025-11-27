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
from tools.agno_tools import SandboxTools, ScrapingTools, TranscriptionTools, ImageAnalysisTools
from tools.scraping import ScrapingTool
from tools.history_tools import HistoryTools
from history import HistoryManager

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
        self.scraping_tools: Optional[ScrapingTools] = None
        self.execute_javascript: Optional[ExecuteJavaScript] = None
        self.transcription_tools: Optional[TranscriptionTools] = None
        self.image_analysis_tools: Optional[ImageAnalysisTools] = None
        self.history_tools: Optional[HistoryTools] = None
        self.history_manager: Optional[HistoryManager] = None
        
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
        self.execute_javascript = ScrapingTools()
        self.transcription_tools = TranscriptionTools()
        self.image_analysis_tools = ImageAnalysisTools()
        self.history_tools = HistoryTools()
        self.history_manager = HistoryManager()
        
        # Initialize Agno Agent
        api_key = os.getenv("AIPROXY_TOKEN")
        model = OpenAIChat(
            id="openai/gpt-5-nano",
            base_url="https://aipipe.org/openrouter/v1",
            api_key=api_key,
            temperature=0.2
        )
        
        self.agno_agent = Agent(
            model=model,
            description="You are an expert quiz solver. You can analyze data, run python code, and find answers.",
            tools=[self.sandbox_tools.execute_python, self.scraping_tools.scrape_page, self.transcription_tools.transcribe_audio, self.image_analysis_tools.analyze_image, self.history_tools.search_history, self.execute_javascript.execute_javascript],
            # output_schema=TaskResult,  <-- REMOVED to allow ReAct loop
            instructions="""
            You are a quiz solver agent.
            
            **GOAL**
            Solve the task on the current page.
            
            **TOOLS**
            - `scrape_page(url)`: Scrape a web page to extract text, links, and audio sources. REQUIRED for finding hidden answers on linked pages.
            - `execute_javascript(code)`: Execute JavaScript code in the sandbox for finding hidden answers on linked pages.
            - `transcribe_audio(url)`: Transcribe audio from a URL. REQUIRED if the page contains an audio file.
            - `analyze_image(image_path, query)`: Analyze an image/screenshot. REQUIRED if the page content is in an image or canvas. Default path is "screenshot.png".
            - `execute_python(code)`: Run Python code in the sandbox. Useful for data analysis, math, or processing CSVs.
            - `search_history(query)`: Search previous quiz questions and answers. Use this if the current task seems related to a previous one. Search query is the URL of the previous quiz page.
            
            **STRATEGY**
            1. **Analyze**: Read the content to understand the problem. Be smart. Read console logs if available as sometimes they directly give the answer.
            2. **Hidden Info**: 
               - If the task requires finding hidden info or checking another page, **YOU MUST use `scrape_page(url)`** on the relevant link. Do not guess.
               - **NEVER guess content from a link. You MUST use `scrape_page(url)` to read it.**
               - Before answering, explicitly state: "I need to check [URL] so I will use scrape_page".
               - For quizzes involving secret codes, return the code EXACTLY how it is (or changed as per the instructions). Do not add any extra characters or spaces.
            3. **Audio/Image**: 
               - If there is an audio file, **YOU MUST use `transcribe_audio(url)`**.
               - If there is a screenshot available (check page content), **YOU MUST use `analyze_image()`** to see the question.
            4. **Data Analysis**: If the task requires math or processing data (like a CSV), use `execute_python` to write a script. DO NOT TRY TO GUESS RANDOMLY.
               - You can use `requests` to download files.
               - You can use `pandas` and `numpy`.
               - **CRITICAL**: If the CSV is just a list of numbers, use `pd.read_csv(..., header=None)` so you don't lose the first row.
               - **CRITICAL**: Do NOT print the entire dataframe. It will be truncated. Calculate the answer IN PYTHON and print ONLY the result.
            5. **Direct Answer**: If the answer is directly in the text, just provide it. 
            6. Email number for '23f2004791@ds.iitm.ac.in' is 55166 using sha1 hash. You can use it if needed. But DO NOT confuse it for anything else based on your assumptions.
            7. If sometimes the answer is wrong when previously you submitted it in some format (integer/string/float) try submitting it in another format.
            **OUTPUT**
            When you have the final answer, return a JSON object with the following structure:
            {
                "answer": "the answer value (string, number, float, list, etc.)",
                "submit_url": "the submission url",
                "reasoning": "brief explanation"
            }
            If submission url is not available, use https://tds-llm-analysis.s-anand.net/submit to submit.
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
        import time
        
        start_time = time.time()
        
        for attempt in range(state.max_attempts):
            state.attempts = attempt + 1
            logger.info(f"Attempt {attempt + 1}/{state.max_attempts}")
            
            # Check if we have enough time for this attempt (except the first one)
            elapsed_time = time.time() - start_time
            remaining_time = 180 - elapsed_time
            
            if attempt > 0 and remaining_time < 20:
                logger.warning(f"Insufficient time for reattempt ({remaining_time:.2f}s left). Stopping attempts.")
                break
            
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
                
                elapsed_time = time.time() - start_time
                logger.info(f"Time elapsed: {elapsed_time:.2f}s")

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
                
                elapsed_time = time.time() - start_time
                logger.info(f"Time elapsed: {elapsed_time:.2f}s")

                # Submit
                submit_url = result_data.get("submit_url")
                if submit_url and not submit_url.startswith("http"):
                    submit_url = urljoin(state.current_url, submit_url)
                
                answer = result_data.get("answer")
                if not answer:
                    logger.error("No answer provided by agent")
                    state.last_error = "No answer provided"
                    continue
                    
                # Determine if this is effectively the last attempt
                # It's last if we are at max attempts OR if we won't have time for another
                # We estimate next attempt needs 30s.
                # Current elapsed + time for this submission processing... 
                # Let's just use the current remaining time check for the NEXT loop.
                # Actually, we need to tell _submit_answer to return the URL if this fails and we can't retry.
                
                # Re-calculate remaining time now
                current_remaining = 180 - (time.time() - start_time)
                is_last_attempt = (attempt == state.max_attempts - 1) or (current_remaining < 30)
                
                # Submit directly
                result = await self._submit_answer(
                    answer=answer,
                    submit_url=submit_url,
                    state=state,
                    payload_key=result_data.get("payload_key", "answer"),
                    is_last_attempt=is_last_attempt
                )
                
                if result == "COMPLETED":
                    return None # Signal to stop quiz
                
                if result:
                    return result
                
                # If result is None, it means wrong answer or error, so we continue to next attempt
                logger.info("Submission failed or wrong answer. Retrying...")
                
            except Exception as e:
                logger.error(f"Agno Agent failed: {e}")
                state.last_error = str(e)
        
        return None

    async def _submit_answer(self, answer, submit_url, state, payload_key="answer", is_last_attempt=False):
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
                    # Save to history
                    if self.history_manager:
                        self.history_manager.add_entry(
                            url=state.current_url,
                            question=f"Solved question at {state.current_url}", # Ideally we'd pass the question text here
                            answer=str(answer),
                            reasoning="Solved by agent"
                        )
                    
                    if res.get("url"):
                        return res.get("url")
                    else:
                        # Correct but no URL -> Quiz Completed
                        logger.info("Correct answer but no next URL. Quiz Completed.")
                        return "COMPLETED"
                else:
                    logger.warning(f"Wrong answer: {res.get('reason')}")
                    # if delay is not present set it to 0
                    if res.get("delay") is None:
                        res["delay"] = 0
                    
                    # Return URL if we are forced to move on (last attempt or high delay)
                    if res.get("url") and (is_last_attempt or res.get("delay") >= 150):
                        logger.info("Moving to next question despite wrong answer (last attempt or delay).")
                        return res.get("url")
                    else:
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
        
        image_msg = ""
        if page_data.get('screenshot_path'):
            image_msg = f"\nSCREENSHOT CAPTURED: {page_data['screenshot_path']}\n(Use `analyze_image` to see the content)\n"
        
        return f"""
        Current Page URL: {page_data['url']}
        
        Page Content:
        ---
        {page_data['text']}
        ---
        {image_msg}
        
        Links:
        {links_str}
        {audio_msg}

        Console Logs:
        {chr(10).join(page_data.get('console_logs', []))}
        
        Your goal is to solve the task on this page.
        
        GUIDELINES:
        1. **Analyze**: Read the content to understand the problem.
        2. **Tools**: You have tools for:
            - `scrape_page(url)`: Scraping web pages (REQUIRED for hidden answers).
            - `execute_python(code)`: Executing Python code for data analysis/math.
            - `transcribe_audio(audio_url)`: Transcribing audio from a given URL.
            - `analyze_image(image_path)`: Analyzing screenshots (default: "screenshot.png").
            - `search_history(query)`: Search previous quiz questions and answers.
        
        3. **Strategy**:
            - If the task requires finding hidden info, **scrape the linked page** using `scrape_page`.
            - If the task involves audio, **transcribe it** using `transcribe_audio`.
            - If a screenshot is available, **analyze it** using `analyze_image`.
            - If the task requires math or data analysis (e.g. CSV), use `execute_python` to write a script.
            - If the task is simple, you can solve it directly.
            - Make sure to not add extra spaces or newlines in the answer.
        
        4. **Output**:
           - Return ONLY a JSON object with the answer.
           - The "answer" field can be any type (string, number, list, object) as required by the question.
        """
        
        """
        When you have the final answer, return a JSON object with the following structure:
        {
            "answer": "the answer value (string, number, float, list, etc.)",
            "submit_url": "the submission url",
            "reasoning": "brief explanation"
        }
        If submission url is not available, use https://tds-llm-analysis.s-anand.net/submit to submit.
        """
