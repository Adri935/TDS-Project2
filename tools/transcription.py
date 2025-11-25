"""Transcription tool for audio/video files."""
import logging
import tempfile
import os
from typing import Optional
import requests
from openai import OpenAI
from dotenv import load_dotenv

from tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)
load_dotenv()


class TranscriptionTool(BaseTool):
    """Tool for transcribing audio/video files using Whisper API."""
    
    def __init__(self):
        """Initialize the transcription tool with OpenAI client."""
        api_key = os.getenv("AIPROXY_TOKEN")
        if not api_key:
            raise ValueError("AIPROXY_TOKEN not found in environment variables")
        
        self.client = OpenAI(
            base_url="https://aipipe.org/openrouter/v1",
            api_key=api_key,
        )
    
    @property
    def name(self) -> str:
        return "transcribe_audio"
    
    @property
    def description(self) -> str:
        return "Transcribe audio or video files from a URL using Whisper API"
    
    async def execute(self, audio_url: str) -> ToolResult:
        """
        Transcribe audio from a URL.
        
        Args:
            audio_url: URL of the audio/video file
            
        Returns:
            ToolResult with transcription text or error
        """
        try:
            logger.info(f"Downloading audio from {audio_url}...")
            response = requests.get(audio_url, timeout=30)
            response.raise_for_status()
            
            # Determine file extension
            suffix = os.path.splitext(audio_url)[1] or ".mp3"
            
            # Save to temporary file
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
                f.write(response.content)
                temp_file = f.name
            
            logger.info("Transcribing audio...")
            with open(temp_file, "rb") as audio_file:
                transcription = self.client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file
                )
            
            # Clean up
            os.remove(temp_file)
            
            logger.info(f"Transcription successful: {transcription.text[:100]}...")
            return ToolResult(
                success=True,
                data=transcription.text,
                metadata={"audio_url": audio_url}
            )
            
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return ToolResult(
                success=False,
                error=f"Transcription failed: {str(e)}"
            )
    
    def get_schema(self):
        """Return the schema for this tool."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "audio_url": {
                    "type": "string",
                    "description": "URL of the audio/video file to transcribe"
                }
            }
        }
