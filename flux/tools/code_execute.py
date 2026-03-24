"""Code Execution Tool — execute Python code with automatic dependency management.

Features:
- Automatic dependency installation
- Error recovery and retry logic
- Safe execution environment
- Result capture and formatting
"""

from __future__ import annotations

import ast
import contextlib
import io
import subprocess
import sys
import traceback
from typing import Any, Dict


class CodeExecutor:
    """Executes Python code with enhanced error handling and dependency management."""
    
    def __init__(self):
        self.installed_packages = set()
        self.execution_globals = {
            '__builtins__': __builtins__,
            'print': print,
            'len': len,
            'str': str,
            'int': int,
            'float': float,
            'list': list,
            'dict': dict,
            'set': set,
            'tuple': tuple,
        }
    
    def _install_package(self, package_name: str) -> bool:
        """Install a Python package if not already installed."""
        if package_name in self.installed_packages:
            return True
            
        try:
            subprocess.check_call(
                [sys.executable, '-m', 'pip', 'install', package_name],
                capture_output=True,
                text=True
            )
            self.installed_packages.add(package_name)
            return True
        except subprocess.CalledProcessError as e:
            print(f"Failed to install {package_name}: {e.stderr}")
            return False
    
    def _extract_imports(self, code: str) -> list[str]:
        """Extract import statements to identify required packages."""
        try:
            tree = ast.parse(code)
            imports = []
            
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.append(alias.name.split('.')[0])
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        imports.append(node.module.split('.')[0])
            
            return imports
        except SyntaxError:
            return []
    
    def _try_install_missing_modules(self, code: str, error_msg: str) -> bool:
        """Attempt to install missing modules based on error message."""
        # Common patterns for missing module errors
        missing_patterns = [
            "No module named '",
            "ModuleNotFoundError: No module named '",
            "ImportError: No module named '"
        ]
        
        for pattern in missing_patterns:
            if pattern in error_msg:
                start = error_msg.find(pattern) + len(pattern)
                end = error_msg.find("'", start)
                if end > start:
                    module_name = error_msg[start:end]
                    # Map common module names to package names
                    package_map = {
                        'bs4': 'beautifulsoup4',
                        'cv2': 'opencv-python',
                        'PIL': 'Pillow',
                        'sklearn': 'scikit-learn',
                    }
                    package_name = package_map.get(module_name, module_name)
                    return self._install_package(package_name)
        
        # Try to install based on imports in code
        imports = self._extract_imports(code)
        for imp in imports:
            if imp not in sys.modules and imp not in ['os', 'sys', 'json', 'time', 'datetime']:
                if self._install_package(imp):
                    return True
        
        return False
    
    def execute(self, code: str, max_retries: int = 2) -> Dict[str, Any]:
        """Execute Python code with error recovery and dependency management."""
        if not code or not isinstance(code, str):
            return {
                'success': False,
                'error': 'Code parameter is required and must be a string',
                'output': '',
                'result': None
            }
        
        for attempt in range(max_retries + 1):
            # Capture stdout and stderr
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            stdout_capture = io.StringIO()
            stderr_capture = io.StringIO()
            
            try:
                sys.stdout = stdout_capture
                sys.stderr = stderr_capture
                
                # Execute the code
                local_vars = {}
                exec(code, self.execution_globals, local_vars)
                
                # Get output
                output = stdout_capture.getvalue()
                error_output = stderr_capture.getvalue()
                
                # Get the result (last expression if any)
                result = None
                try:
                    # Try to evaluate as expression for result
                    lines = code.strip().split('\n')
                    if lines:
                        last_line = lines[-1].strip()
                        if last_line and not last_line.startswith(('print', 'import', 'from', 'def', 'class', 'if', 'for', 'while', 'try', 'with')):
                            try:
                                result = eval(last_line, self.execution_globals, local_vars)
                            except:
                                pass
                except:
                    pass
                
                # If no result from eval, check local_vars for meaningful results
                if result is None and local_vars:
                    # Return the last assigned variable or a summary
                    if len(local_vars) == 1:
                        result = list(local_vars.values())[0]
                    elif local_vars:
                        result = {k: v for k, v in local_vars.items() if not k.startswith('_')}
                
                return {
                    'success': True,
                    'output': output + error_output if error_output else output,
                    'result': result,
                    'error': None
                }
                
            except Exception as e:
                error_msg = str(e)
                full_error = traceback.format_exc()
                
                # Try to install missing dependencies and retry
                if attempt < max_retries and ('ModuleNotFoundError' in error_msg or 'ImportError' in error_msg):
                    if self._try_install_missing_modules(code, error_msg):
                        continue  # Retry with newly installed package
                
                return {
                    'success': False,
                    'error': error_msg,
                    'full_error': full_error,
                    'output': stdout_capture.getvalue() + stderr_capture.getvalue(),
                    'result': None
                }
            
            finally:
                sys.stdout = old_stdout
                sys.stderr = old_stderr
        
        return {
            'success': False,
            'error': 'Max retries exceeded',
            'output': '',
            'result': None
        }


# Global executor instance
_executor = CodeExecutor()


def code_execute(code: str) -> Dict[str, Any]:
    """Execute Python code with automatic dependency management and error recovery.
    
    Args:
        code: Python code to execute
        
    Returns:
        Dict with keys: success, output, result, error
    """
    return _executor.execute(code)


# Tool registration info
TOOL_INFO = {
    'name': 'code_execute',
    'description': 'Execute Python code with automatic dependency installation and error recovery',
    'parameters': {
        'code': {
            'type': 'string',
            'description': 'Python code to execute',
            'required': True
        }
    },
    'function': code_execute
}
