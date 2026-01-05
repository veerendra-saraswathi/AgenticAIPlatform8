from typing import Callable, Optional, Any
from langchain_core.tools import BaseTool
from pydantic import PrivateAttr


class KernelExecutorTool(BaseTool):
    """
    LangChain Tool adapter that forwards execution
    to the AgenticAIPlatform kernel.
    """

    name: str = "kernel_executor"
    description: str = "Executes actions via the AgenticAIPlatform kernel"

    # ✅ Pydantic-safe private attribute
    _kernel_executor: Callable[[str], str] = PrivateAttr()

    def __init__(
        self,
        kernel_executor: Optional[Callable[[str], str]] = None,
    ):
        super().__init__()
        self._kernel_executor = kernel_executor or self._default_executor

    # --------------------------------------------------
    # Internal execution
    # --------------------------------------------------

    def _default_executor(self, instruction: str) -> str:
        return f"[KERNEL DRY-RUN] {instruction}"

    # --------------------------------------------------
    # LangChain Tool interface
    # --------------------------------------------------

    def _run(self, input: str, **kwargs: Any) -> str:
        return self._kernel_executor(input)

    async def _arun(self, input: str, **kwargs: Any) -> str:
        return self._run(input, **kwargs)
