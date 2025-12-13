"""Web scraping tool using Playwright."""
import logging
from typing import List, Dict, Any, Optional
from urllib.parse import urljoin
from bs4 import BeautifulSoup
from playwright.async_api import Page

from tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class ScrapingTool(BaseTool):
    """Tool for scraping web pages using Playwright."""
    
    def __init__(self, page: Optional[Page] = None):
        """
        Initialize the scraping tool.
        
        Args:
            page: Optional Playwright page instance (if already initialized)
        """
        self.page = page
    
    @property
    def name(self) -> str:
        return "scrape_page"
    
    @property
    def description(self) -> str:
        return "Scrape a web page to extract text, links, and audio sources"
    
    async def execute(
        self,
        url: str,
        extract_audio: bool = True,
        extract_links: bool = True
    ) -> ToolResult:
        """
        Scrape a web page and extract content.
        
        Args:
            url: URL to scrape
            extract_audio: Whether to extract audio sources
            extract_links: Whether to extract links
            
        Returns:
            ToolResult with extracted data
        """
        if not self.page:
            return ToolResult(
                success=False,
                error="Page instance not initialized"
            )
        
        try:
            logger.info(f"Scraping page: {url}")
            
            # Capture console logs
            console_logs = []
            async def console_handler(msg):
                log_entry = f"[{msg.type}] {msg.text}"
                
                # Try to get full object details if available
                if msg.args:
                    try:
                        args_data = []
                        for arg in msg.args:
                            try:
                                val = await arg.json_value()
                                args_data.append(str(val))
                            except:
                                args_data.append(str(arg))
                        if args_data:
                            log_entry += f" Full Args: {' '.join(args_data)}"
                    except Exception:
                        pass
                
                console_logs.append(log_entry)
            
            self.page.on("console", console_handler)

            try:
                # Navigate to the page if not already there or if it's a new URL
                if self.page.url != url:
                    await self.page.goto(url, timeout=60000)
                
                # Wait for network idle to ensure dynamic content loads
                try:
                    await self.page.wait_for_load_state("networkidle", timeout=10000)
                except Exception:
                    logger.warning("Network idle timeout, proceeding with current content")
                
                # Wait for delayed logs
                await self.page.wait_for_timeout(2000)

                # Get HTML content
                html_content = await self.page.content()
                soup = BeautifulSoup(html_content, 'html.parser')

                # Get the title
                title = soup.title
                if title:
                    title = title.string
                else:
                    title = ""
                
                # Flatten code blocks to ensure URLs are continuous
                for code in soup.find_all('code'):
                    for br in code.find_all('br'):
                        br.replace_with('\n')
                    code.string = code.get_text(separator='', strip=False)
                
                # Extract text content
                text_content = soup.get_text(separator='\n', strip=True)
                
                # Extract links
                links = []
                if extract_links:
                    for a in soup.find_all('a', href=True):
                        link_text = a.get_text(strip=True)
                        href = a['href']
                        # Resolve relative URLs
                        if not href.startswith('http'):
                            href = urljoin(url, href)
                        links.append({
                            "text": link_text,
                            "href": href
                        })
                
                # Extract audio sources
                audio_sources = []
                if extract_audio:
                    # Check audio tags
                    for audio in soup.find_all('audio'):
                        if audio.get('src'):
                            src = audio['src']
                            if not src.startswith('http'):
                                src = urljoin(url, src)
                            audio_sources.append(src)
                        
                        # Check source tags within audio
                        for source in audio.find_all('source', src=True):
                            src = source['src']
                            if not src.startswith('http'):
                                src = urljoin(url, src)
                            audio_sources.append(src)
                
                data = {
                    "title": title,
                    "text": text_content,
                    "links": links,
                    "audio_sources": audio_sources,
                    "console_logs": console_logs,
                    "url": url
                }

                # Check for canvas
                if soup.find('canvas'):
                    logger.info("Canvas element found. Taking screenshot.")
                    screenshot_bytes = await self.page.screenshot(full_page=True)
                    
                    # Save to file
                    import os
                    data_dir = os.getenv("DATA_DIR", ".")
                    screenshot_path = os.path.join(data_dir, "screenshot.png")
                    with open(screenshot_path, "wb") as f:
                        f.write(screenshot_bytes)
                    
                    data["screenshot_path"] = screenshot_path
                    logger.info(f"Screenshot saved to {screenshot_path}")
                
                logger.info(f"Scraping successful: {len(links)} links, {len(audio_sources)} audio sources, {len(console_logs)} console logs")
                return ToolResult(
                    success=True,
                    data=data,
                    metadata={
                        "link_count": len(links),
                        "audio_count": len(audio_sources),
                        "console_log_count": len(console_logs)
                    }
                )
            finally:
                self.page.remove_listener("console", console_handler)
            
        except Exception as e:
            logger.error(f"Scraping failed: {e}")
            return ToolResult(
                success=False,
                error=f"Scraping failed: {str(e)}"
            )
    
    def get_schema(self):
        """Return the schema for this tool."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "url": {
                    "type": "string",
                    "description": "URL of the page to scrape"
                },
                "extract_audio": {
                    "type": "boolean",
                    "description": "Whether to extract audio sources",
                    "default": True
                },
                "extract_links": {
                    "type": "boolean",
                    "description": "Whether to extract links",
                    "default": True
                }
            }
        }
