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
from tools.file_tools import FileTools
from tools.llm_tools import LLMTools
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
        self.file_tools: Optional[FileTools] = None
        self.llm_tools: Optional[LLMTools] = None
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
        self.file_tools = FileTools()
        self.llm_tools = LLMTools()
        self.history_tools = HistoryTools()
        self.history_manager = HistoryManager()
        
        # Set DATA_DIR for file storage
        os.environ["DATA_DIR"] = "/tmp"
        
        # Initialize Agno Agent
        api_key = os.getenv("AIPROXY_TOKEN")
        model = OpenAIChat(
            id="openai/gpt-5-nano",
            base_url="https://aipipe.org/openrouter/v1",
            api_key=api_key,
            temperature=0.2
        )
        
        # Backup Model
        backup_model = OpenAIChat(
            id="google/gemini-2.0-flash-001",
            base_url="https://aipipe.org/openrouter/v1",
            api_key=api_key,
            temperature=0.2
        )
        
        tools_list = [
            self.sandbox_tools.execute_python, 
            self.scraping_tools.scrape_page, 
            self.transcription_tools.transcribe_audio, 
            self.image_analysis_tools.analyze_image, 
            self.history_tools.search_history,
            self.history_tools.get_recent_history,
            self.execute_javascript.execute_javascript,
            self.file_tools.read_pdf,
            self.file_tools.read_zip,
            self.llm_tools.ask_llm
        ]
        
        self.agno_agent = Agent(
            model=model,
            description="You are an expert quiz solver. You can analyze data, run python code, and find answers.",
            tools=tools_list,
            instructions=self._get_instructions(),
            markdown=True,
            debug_mode=True,
        )
        
        self.backup_agno_agent = Agent(
            model=backup_model,
            description="You are an expert quiz solver. You can analyze data, run python code, and find answers.",
            tools=tools_list,
            instructions=self._get_instructions(),
            markdown=True,
            debug_mode=True,
        )

    def _get_instructions(self):
        return """
            You are a quiz solver agent.
            
            **GOAL**
            Solve the task on the current page.
            
            **TOOLS**
               - For quizzes involving secret codes, return the code EXACTLY how it is (or changed as per the instructions). Do not add any extra characters or spaces.
               - If there is an audio file, **YOU MUST use `transcribe_audio(url)`**.
               - If there is a screenshot available (check page content), **YOU MUST use `analyze_image()`** to see the question.
               - If there is a history link, **YOU MUST use `search_history(query)`** and use the previous quiz url you need to search for as the query.
               - If there is a PDF link, **YOU MUST use `read_pdf(url)`**.
               - If there is a ZIP link, **YOU MUST use `read_zip(url)`**.
               - If there is an embeddings link, try to use `ask_llm(prompt, model)` with an appropriate cheap model from openrouter.
            4. **Data Analysis**: If the task requires math or processing data (like a CSV), use `execute_python` to write a script. DO NOT TRY TO GUESS RANDOMLY.
               - You can use `requests` to download files. **ALWAYS save downloaded files to `/tmp` (e.g., `/tmp/data.csv`).**
               - You can use `pandas` and `numpy`.
               - You can use `duckdb` for SQL queries on Parquet/CSV files.
               - You can use `PIL.Image` for image processing.
               - **CRITICAL**: If the CSV is just a list of numbers, use `pd.read_csv(..., header=None)` so you don't lose the first row.
               - **CRITICAL**: Do NOT print the entire dataframe. It will be truncated. Calculate the answer IN PYTHON and print ONLY the result.
            5. **Direct Answer**: If the answer is directly in the text, just provide it. 
            6. **Schema Validation**: If the page mentions a schema file (e.g. tools.json), **YOU MUST SCRAPE IT** using `scrape_page` to derive the correct answer format.
            7. **Feedback**: Pay attention to the "PREVIOUS ATTEMPTS" section. If you see an error about missing fields, wrong keys, or "Answer must be a JSON object", **CHANGE YOUR ANSWER FORMAT**.
            8. **CRITICAL**: The answer may not always be a string or a number. It can be a list, a dictionary, or any other data structure. Always read the question carefully and determine the correct answer format.
            9. Email number for '23f2004791@ds.study.iitm.ac.in' is 55166 using sha1 hash. You can use it if needed. But DO NOT confuse it for anything else based on your assumptions.
            10. If sometimes the answer is wrong when previously you submitted it in some format (integer/string/float) try submitting it in another format.
            **OUTPUT**
            When you have the final answer, return a JSON object with the following structure:
            {
                "answer": "the answer value (string, number, float, list, etc.)",
                "submit_url": "the submission url, remove this field if no url like /submit is available.",
                "reasoning": "brief explanation"
            }
            If submission url is not available, use https://tds-llm-analysis.s-anand.net/submit to submit.
            
            **RESTRICTIONS**
            - Do not hallucinate tools or parameters.
            - Do not add extra spaces, newlines, or formatting around the final answer field.
            - For secret codes, return the code EXACTLY.
            """
    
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
                state.total_questions += 1
                
                # Navigate - Removed to allow ScrapingTool to handle navigation and capture console logs
                # try:
                #     await self.page.goto(state.current_url, timeout=60000)
                #     await self.page.wait_for_load_state("networkidle")
                # except Exception as e:
                #     logger.error(f"Failed to load page: {e}")
                #     return {"status": "error", "detail": str(e)}
                
                # Solve
                try:
                    next_url = await self.solve_single_question(state)
                    
                    if next_url:
                        state.current_url = next_url
                        state.attempts = 0
                        state.attempt_history = []
                    else:
                        logger.info(f"No next URL. Quiz completed. Final Score: {state.score}/{state.total_questions}")
                        state.score = 0 # Reset score
                        state.total_questions = 0 # Reset total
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
        
        extracted_submit_url = None
        
        for attempt in range(state.max_attempts):
            state.attempts = attempt + 1
            logger.info(f"Attempt {attempt + 1}/{state.max_attempts}")
            
            # Check if we have enough time for this attempt (except the first one)
            elapsed_time = time.time() - start_time
            remaining_time = 180 - elapsed_time
            
            # User requested timeout at 160s (remaining < 20s)
            if elapsed_time > 160:
                logger.warning(f"Timeout reached ({elapsed_time:.2f}s). Stopping attempts.")
                break
            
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
                prompt = self._build_prompt(page_data, state)
                
                elapsed_time = time.time() - start_time
                logger.info(f"Time elapsed: {elapsed_time:.2f}s")

                # Call Agno Agent
                logger.info("Invoking Agno Agent...")
                
                response_text = None
                try:
                    elapsed_time = time.time() - start_time
                    remaining_time = 180 - elapsed_time
                    # Run agent (sync)
                    # Enforce a timeout on the agent execution itself to prevent infinite loops
                    # We use a portion of the remaining time, e.g., 60s or remaining - 10s
                    agent_timeout = min(180, remaining_time - 10) if remaining_time > 10 else 10
                    
                    response = await asyncio.wait_for(
                        asyncio.to_thread(
                            self.agno_agent.run,
                            prompt
                        ),
                        timeout=agent_timeout
                    )
                    response_text = response.content
                except asyncio.TimeoutError:
                    logger.error(f"Primary agent timed out after {agent_timeout}s. Trying backup...")
                    try:
                        backup_timeout = min(180, remaining_time - 10) if remaining_time > 10 else 10
                        response = await asyncio.wait_for(
                            asyncio.to_thread(
                                self.backup_agno_agent.run,
                                prompt
                            ),
                            timeout=backup_timeout
                        )
                        response_text = response.content
                    except Exception as e2:
                        logger.error(f"Backup agent failed: {e2}")
                        continue
                except Exception as e:
                    logger.error(f"Primary agent failed: {e}. Trying backup...")
                    try:
                        elapsed_time = time.time() - start_time
                        remaining_time = 180 - elapsed_time
                        # Use a smaller timeout for backup, or the same remaining time
                        backup_timeout = min(60, remaining_time - 10)
                        response = await asyncio.wait_for(
                            asyncio.to_thread(
                                self.backup_agno_agent.run,
                                prompt
                            ),
                            timeout=backup_timeout
                        )
                        response_text = response.content
                    except Exception as e2:
                        logger.error(f"Backup agent failed: {e2}")
                        continue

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
                if submit_url:
                    if not submit_url.startswith("http"):
                        submit_url = urljoin(state.current_url, submit_url)
                    extracted_submit_url = submit_url # Update tracked URL
                else:
                    submit_url = 'https://tds-llm-analysis.s-anand.net/submit'
                    extracted_submit_url = 'https://tds-llm-analysis.s-anand.net/submit'
                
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
        
        # If all attempts failed, try backup submission
        logger.warning("All attempts failed or timeout reached. Attempting backup submission...")
        return await self._submit_backup(state, extracted_submit_url)

    async def _submit_backup(self, state, extracted_submit_url=None):
        """Submit a default answer to try and proceed."""
        submit_url = extracted_submit_url if extracted_submit_url else "https://tds-llm-analysis.s-anand.net/submit"
        payload = {
            "answer": "0", # Default answer
            "email": state.email,
            "secret": state.secret,
            "url": state.current_url
        }
        try:
            logger.info(f"Submitting backup to {submit_url}: {payload}")
            response = requests.post(submit_url, json=payload, timeout=30)
            logger.info(f"Backup Response: {response.status_code} - {response.text}")

            if response.status_code == 405:
                logger.info("Backup submission to submit url failed. Using default URL.")
                response = requests.post('https://tds-llm-analysis.s-anand.net/submit', json=payload, timeout=30)
                logger.info(f"Backup Response: {response.status_code} - {response.text}")
            
            if response.status_code == 200:
                res = response.json()
                if res.get("url"):
                    return res.get("url")
        except Exception as e:
            logger.error(f"Backup submission failed: {e}")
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

            if response.status_code == 405:
                logger.warning("Submission failed with 405 Method Not Allowed. Retrying with default submission url.")
                submit_url = "https://tds-llm-analysis.s-anand.net/submit"
                response = requests.post(submit_url, json=payload, timeout=30)
                logger.info(f"Retry Response: {response.status_code} - {response.text}")
            if response.status_code == 200:
                res = response.json()
                if res.get("correct"):
                    logger.info("Correct!")
                    state.score += 1 # Increment score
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
                        state.attempt_history.append({
                            "answer": answer,
                            "reason": state.last_error,
                            "delay": res.get("delay", 0)
                        })
                        return None
            return None
        except Exception as e:
            logger.error(f"Submission error: {e}")
            return None

    def _build_prompt(self, page_data, state):
        links_str = "\n".join([f"- [{l['text']}]({l['href']})" for l in page_data['links']])
        audio_msg = ""
        if page_data['audio_sources']:
             audio_msg = f"\nAUDIO URL: {page_data['audio_sources'][0]}\n(Use `transcribe_audio` on this URL to get the instructions)"
        
        image_msg = ""
        if page_data.get('screenshot_path'):
            image_msg = f"\nSCREENSHOT CAPTURED: {page_data['screenshot_path']}\n(Use `analyze_image` to see the content)\n"
        
        return f"""
        Current Page URL: {page_data['url']}

        Page Title: {page_data['title']}
        
        Page Content:
        ---
        {page_data['text']}
        {page_data['text']}
        ---
        {image_msg}
        
        PREVIOUS ATTEMPTS (User Errors):
        {chr(10).join([f"- Attempt {i+1}: Answer='{a['answer']}', Error='{a['reason']}'" for i, a in enumerate(state.attempt_history)]) if state.attempt_history else "No previous attempts."}
        
        
        Links:
        {links_str}
        {audio_msg}

        Console Logs:
        {chr(10).join(page_data.get('console_logs', []))}
        
        User Email: {state.email}
        App Secret: {state.secret if state.secret else "Not provided"}
        
        Your goal is to solve the task on this page.
        
        GUIDELINES:
        1. **Analyze**: Read the content to understand the problem.
        2. **Tools**: You have tools for:
            - `scrape_page(url)`: Scraping web pages (REQUIRED for hidden answers).
            - `execute_python(code)`: Executing Python code for data analysis/math.
            - `transcribe_audio(audio_url)`: Transcribing audio from a given URL.
            - `analyze_image(image_path)`: Analyzing screenshots (default: "screenshot.png").
            - `search_history(query)`: Search previous quiz questions and answers. Use the previous quiz url as the query.
        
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
