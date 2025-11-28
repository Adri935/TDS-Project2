"""Agno-compatible tools for the agent."""
from agno.agent import Agent
from agno.tools import Toolkit
from sandbox import Sandbox
from sandbox import Sandbox
import json
from typing import Optional

class SandboxTools(Toolkit):
    """Tools for executing code in the sandbox."""
    
    def __init__(self, sandbox: Sandbox):
        self.sandbox = sandbox
        super().__init__(
            name="Sandbox Tools",
            tools=[
                self.execute_python
            ]
        )

    def execute_python(self, code: str, dependencies: Optional[list[str]] = None) -> str:
        """
        Execute Python code and return the output.
        
        Args:
            code: The Python code to execute.
            dependencies: Optional list of pip packages to install (e.g. ["scipy", "qrcode"]).
            
        Returns:
            JSON string containing stdout, stderr, and success status.
        """
        if dependencies:
            # Run using uv run in subprocess (now synchronous)
            result = self.sandbox.execute_python(code, dependencies)
        else:
            # Run synchronously using exec() (faster, no overhead)
            result = self.sandbox.execute_python_exec(code)
        
        return json.dumps({
            "success": result.success,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode,
            "error": result.error
        })

class ScrapingTools(Toolkit):
    """Tool for scraping web pages."""
    
    def __init__(self):
        super().__init__(
            name="Scraping Tools",
            tools=[
                self.scrape_page,
                self.execute_javascript
            ]
        )

    def scrape_page(self, url: str) -> str:
        """
        Scrape a web page to extract text, links, and audio sources.
        
        Args:
            url: The URL to scrape.
            
        Returns:
            JSON with page content and links.
        """
        from playwright.sync_api import sync_playwright
        from bs4 import BeautifulSoup
        import threading
        
        result = {}
        
        def run_playwright():
            try:
                with sync_playwright() as p:
                    browser = p.chromium.launch(headless=True)
                    page = browser.new_page()
                    
                    # Capture console logs
                    console_logs = []
                    # Note: In sync_playwright, handlers are synchronous. 
                    # We can't await json_value() easily here without running a loop, 
                    # but sync_playwright objects have sync methods.
                    def console_handler(msg):
                        log_entry = f"[{msg.type}] {msg.text}"
                        if msg.args:
                            try:
                                args_data = []
                                for arg in msg.args:
                                    try:
                                        # In sync API, json_value() is synchronous
                                        val = arg.json_value()
                                        args_data.append(str(val))
                                    except:
                                        args_data.append(str(arg))
                                if args_data:
                                    log_entry += f" Full Args: {' '.join(args_data)}"
                            except Exception:
                                pass
                        console_logs.append(log_entry)
                    page.on("console", console_handler)
                    
                    page.goto(url)
                    try:
                        page.wait_for_load_state("networkidle", timeout=10000)
                    except Exception:
                        pass
                        
                    # Wait for delayed logs
                    page.wait_for_timeout(2000)
                    
                    html_content = page.content()
                    browser.close()

                    # Parse with BS4
                    soup = BeautifulSoup(html_content, 'html.parser')
                    
                    # Flatten code blocks to ensure URLs are continuous
                    for code in soup.find_all('code'):
                        for br in code.find_all('br'):
                            br.replace_with('\n')
                        code.string = code.get_text(separator='', strip=False)
                        
                    text_content = soup.get_text(separator='\n', strip=True)

                    links = []
                    for a in soup.find_all('a', href=True):
                        links.append({"text": a.get_text(strip=True), "href": a['href']})

                    audio_sources = []
                    for audio in soup.find_all('audio'):
                        if audio.get('src'):
                            audio_sources.append(audio['src'])
                        for source in audio.find_all('source', src=True):
                            audio_sources.append(source['src'])

                    result["data"] = {
                        "url": url,
                        "text": text_content,
                        "links": links,
                        "audio_sources": audio_sources,
                        "console_logs": console_logs
                    }
                    result["success"] = True
            except Exception as e:
                result["success"] = False
                result["error"] = str(e)

        # Run in a separate thread to ensure isolation (though sync_playwright handles its own loop, 
        # wrapping in thread is safer if called from an async context)
        thread = threading.Thread(target=run_playwright)
        thread.start()
        thread.join()
        
        if not result.get("success"):
            return f"Error scraping page: {result.get('error')}"
            
        return json.dumps(result["data"])

    def execute_javascript(self, code: str, url: str = None) -> str:
        """
        Execute JavaScript code on a page.
        
        Args:
            code: The JavaScript code to execute.
            url: Optional URL to navigate to before executing.
            
        Returns:
            The result of the execution.
        """
        from playwright.sync_api import sync_playwright
        import threading
        
        result = {}
        
        def run_playwright():
            try:
                with sync_playwright() as p:
                    browser = p.chromium.launch(headless=True)
                    page = browser.new_page()
                    if url:
                        page.goto(url)
                        page.wait_for_load_state("networkidle")
                    
                    # Execute JS
                    # We wrap in a try-catch in JS to ensure we get errors
                    js_result = page.evaluate(code)
                    
                    browser.close()
                    
                    result["success"] = True
                    result["data"] = js_result
            except Exception as e:
                result["success"] = False
                result["error"] = str(e)

        thread = threading.Thread(target=run_playwright)
        thread.start()
        thread.join()
        
        if not result.get("success"):
            return f"Error executing JavaScript: {result.get('error')}"
            
        return json.dumps(result["data"])

class TranscriptionTools(Toolkit):
    """Tool for transcribing audio using Gemini 2.0 Flash."""
    
    def __init__(self):
        super().__init__(
            name="Transcription Tools",
            tools=[
                self.transcribe_audio
            ]
        )

    def transcribe_audio(self, url: str) -> str:
        """
        Transcribe audio from a URL using Gemini 2.0 Flash.
        
        Args:
            url: The URL of the audio file to transcribe.
            
        Returns:
            The transcribed text.
        """
        import base64
        import os
        import requests
        from agno.models.openai import OpenAIChat
        from agno.agent import Agent
        from agno.media import Audio
        
        try:
            # Download audio
            response = requests.get(url)
            if response.status_code != 200:
                return f"Error downloading audio: {response.status_code}"
            
            # Initialize model
            api_key = os.getenv("AIPROXY_TOKEN")
            if not api_key:
                return "Error: AIPROXY_TOKEN not set"
                
            model = OpenAIChat(
                id="google/gemini-2.0-flash-001",
                base_url="https://aipipe.org/openrouter/v1",
                api_key=api_key,
            )
            
            # Create agent for transcription
            agent = Agent(model=model)
            
            # Send to model
            # Use Agno's Audio class
            response = agent.run(
                "Transcribe this audio file exactly as it is spoken.",
                audio=[Audio(content=response.content, format="wav")] 
            )
            
            return response.content
            
        except Exception as e:
            return f"Error transcribing audio: {str(e)}"

class ImageAnalysisTools(Toolkit):
    """Tool for analyzing images using Gemini 2.0 Flash."""
    
    def __init__(self):
        super().__init__(
            name="Image Analysis Tools",
            tools=[
                self.analyze_image
            ]
        )

    def analyze_image(self, image_path: str = None, query: str = "What is in this image?") -> str:
        """
        Analyze an image file using Gemini 2.0 Flash.
        
        Args:
            image_path: Path to the image file (default: "/tmp/screenshot.png" or "screenshot.png").
            query: Question to ask about the image (default: "What is in this image?").
            
        Returns:
            The analysis result.
        """
        import base64
        import os
        
        if image_path is None:
            data_dir = os.getenv("DATA_DIR", ".")
            image_path = os.path.join(data_dir, "screenshot.png")
        import base64
        import os
        from openai import OpenAI
        
        try:
            if not os.path.exists(image_path):
                return f"Error: Image file '{image_path}' not found."
                
            with open(image_path, "rb") as image_file:
                base64_image = base64.b64encode(image_file.read()).decode('utf-8')
            
            api_key = os.getenv("AIPROXY_TOKEN")
            if not api_key:
                return "Error: AIPROXY_TOKEN not set"
                
            client = OpenAI(
                base_url="https://aipipe.org/openrouter/v1",
                api_key=api_key,
            )
            
            response = client.chat.completions.create(
                model="google/gemini-2.0-flash-lite-001",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": query},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ]
            )
            return response.choices[0].message.content
            
        except Exception as e:
            return f"Error analyzing image: {str(e)}"
