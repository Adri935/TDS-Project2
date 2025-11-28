"""Sandbox for safe code execution using subprocess and uv."""
import subprocess
import tempfile
import os
import logging
from typing import List, Optional, Dict, Any
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class ExecutionResult(BaseModel):
    """Result from code execution in the sandbox."""
    success: bool
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    error: Optional[str] = None


class Sandbox:
    """
    A sandbox environment for executing Python code safely.
    Uses subprocess with uv for dependency management.
    Designed to be compatible with Hugging Face Spaces.
    """
    
    def __init__(self, timeout: int = 30):
        """
        Initialize the sandbox.
        
        Args:
            timeout: Maximum execution time in seconds (default: 30)
        """
        self.timeout = timeout
    
    def execute_python(
        self,
        code: str,
        dependencies: Optional[List[str]] = None
    ) -> ExecutionResult:
        """
        Execute Python code in an isolated environment.
        
        Args:
            code: Python code to execute
            dependencies: List of pip package names to install
            
        Returns:
            ExecutionResult with output and status
        """
        if dependencies is None:
            dependencies = []
        
        # Create a temporary file for the code
        with tempfile.NamedTemporaryFile(
            mode='w',
            suffix='.py',
            delete=False
        ) as f:
            f.write(code)
            temp_file = f.name
        
        try:
            # Construct the uv run command
            cmd = ["uv", "run"]
            
            # Add dependencies
            for dep in dependencies:
                cmd.extend(["--with", dep])
            
            # Add the script
            cmd.append(temp_file)
            
            logger.info(f"Executing code with command: {' '.join(cmd)}")
            
            # Execute with timeout
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout
            )
            
            return ExecutionResult(
                success=result.returncode == 0,
                stdout=result.stdout,
                stderr=result.stderr,
                returncode=result.returncode
            )
            
        except subprocess.TimeoutExpired:
            logger.error(f"Code execution timed out after {self.timeout}s")
            return ExecutionResult(
                success=False,
                error=f"Execution timed out after {self.timeout} seconds"
            )
        except Exception as e:
            logger.error(f"Sandbox execution error: {e}")
            return ExecutionResult(
                success=False,
                error=str(e)
            )
        finally:
            # Clean up temp file
            if os.path.exists(temp_file):
                os.remove(temp_file)
    
    def execute_python_exec(
        self,
        code: str,
        dependencies: Optional[List[str]] = None
    ) -> ExecutionResult:
        """
        Execute Python code using exec() in the current process.
        Matches the external repo's behavior.
        
        Args:
            code: Python code to execute
            dependencies: Ignored (libraries are pre-loaded)
            
        Returns:
            ExecutionResult with output and status
        """
        import sys
        import io
        import pandas as pd
        import numpy as np
        import requests
        
        import hashlib
        import duckdb
        from PIL import Image
        
        logger.info("Executing Python code via exec()...")
        
        # Capture stdout
        old_stdout = sys.stdout
        redirected_output = io.StringIO()
        sys.stdout = redirected_output
        
        # Execution context
        local_scope = {
            "pd": pd,
            "np": np,
            "requests": requests,
            "io": io,
            "hashlib": hashlib,
            "duckdb": duckdb,
            "Image": Image
        }
        
        try:
            exec(code, {"__name__": "__main__"}, local_scope)
            output = redirected_output.getvalue()
            return ExecutionResult(
                success=True,
                stdout=output,
                stderr=""
            )
        except Exception as e:
            logger.error(f"Execution error: {e}")
            return ExecutionResult(
                success=False,
                stdout=redirected_output.getvalue(),
                stderr=str(e),
                error=str(e)
            )
        finally:
            sys.stdout = old_stdout

    def execute_python_sync(
        self,
        code: str,
        dependencies: Optional[List[str]] = None
    ) -> ExecutionResult:
        """
        Synchronous version of execute_python.
        Now delegates to execute_python_exec for parity with external repo.
        """
        return self.execute_python_exec(code, dependencies)
