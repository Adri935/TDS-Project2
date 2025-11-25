"""Agno-compatible tools for the agent."""
from agno.agent import Agent
from agno.tools import Toolkit
from sandbox import Sandbox
import json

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

    def execute_python(self, code: str) -> str:
        """
        Execute Python code and return the output.
        
        Args:
            code: The Python code to execute.
            
        Returns:
            JSON string containing stdout, stderr, and success status.
        """
        # Run synchronously using exec()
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
                self.scrape_page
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
                    page.goto(url)
                    page.wait_for_load_state("networkidle")
                    html_content = page.content()
                    browser.close()

                    # Parse with BS4
                    soup = BeautifulSoup(html_content, 'html.parser')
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
                        "audio_sources": audio_sources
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
