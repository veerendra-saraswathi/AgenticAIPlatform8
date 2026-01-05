from langchain.llms import Ollama

class LCPlannerAgent:
    def __init__(self, model="mistral"):
        self.llm = Ollama(model=model)

    def plan(self, goal: str) -> list[str]:
        prompt = f"""
Break the following goal into clear, executable steps.

Goal:
{goal}

Return each step on a new line.
"""
        response = self.llm.invoke(prompt)
        return [line.strip() for line in response.splitlines() if line.strip()]
