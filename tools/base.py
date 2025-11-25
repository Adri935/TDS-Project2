"""Base classes for tools using Pydantic for validation."""
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field


class ToolResult(BaseModel):
    """Result from a tool execution."""
    success: bool
    data: Optional[Any] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class BaseTool(ABC):
    """Base class for all agent tools."""
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Tool name for identification."""
        pass
    
    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description of what the tool does."""
        pass
    
    @abstractmethod
    async def execute(self, **kwargs) -> ToolResult:
        """
        Execute the tool with validated arguments.
        
        Args:
            **kwargs: Tool-specific arguments
            
        Returns:
            ToolResult with success status and data/error
        """
        pass
    
    def get_schema(self) -> Dict[str, Any]:
        """
        Return a JSON schema describing the tool's parameters.
        Can be overridden by subclasses for custom schemas.
        """
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {}
        }
