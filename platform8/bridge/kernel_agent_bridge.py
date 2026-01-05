from agentic_core.agents.executor_agent import ExecutorAgent

class KernelBridge:
    """
    Boundary between LangChain agents and the AgenticAIPlatform kernel.
    """

    def __init__(self, executor: ExecutorAgent):
        self.executor = executor

    def execute_steps(self, steps: list[str]) -> dict:
        plan = self.executor.plan({"steps": steps})
        result = self.executor.execute(plan)
        self.executor.observe(result)
        return result
