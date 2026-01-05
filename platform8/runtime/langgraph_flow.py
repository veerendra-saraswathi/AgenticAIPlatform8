from typing import TypedDict, List

from langgraph.graph import StateGraph, END
from langchain_ollama import OllamaLLM

from platform8.tools.kernel_executor_tool import KernelExecutorTool


# ---------------------------------------------------------
# Graph State
# ---------------------------------------------------------

class AgentState(TypedDict):
    goal: str
    plan: List[str]
    final: str


# ---------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------

def build_graph(kernel_tool: KernelExecutorTool):
    """
    Build a LangGraph flow:

    goal
      ↓
    planner (LLM-only)
      ↓
    executor (kernel tool)
      ↓
    final
    """

    # -----------------------------
    # LLM (Planner only)
    # -----------------------------
    llm = OllamaLLM(
        model="mistral:latest",
        temperature=0.2,
        timeout=120,
    )

    # -----------------------------
    # Planner Node
    # -----------------------------
    def planner(state: AgentState) -> AgentState:
        prompt = f"""
You are a planning agent.

Break the following goal into clear, executable steps.
Return each step as a short imperative sentence.

Goal:
{state["goal"]}
"""

        response = llm.invoke(prompt)

        # Normalize numbered / bullet output
        steps = [
            line.strip(" -0123456789.")
            for line in response.splitlines()
            if line.strip()
        ]

        return {
            "goal": state["goal"],
            "plan": steps,
        }

    # -----------------------------
    # Executor Node (Kernel Tool)
    # -----------------------------
    def executor(state: AgentState) -> AgentState:
        steps = state["plan"]

        # Tool input must be a SINGLE STRING
        instruction = "\n".join(f"- {step}" for step in steps)

        result = kernel_tool.run(instruction)

        return {
            "goal": state["goal"],
            "plan": steps,
            "final": result,
        }

    # -----------------------------------------------------
    # Graph wiring
    # -----------------------------------------------------

    graph = StateGraph(AgentState)

    graph.add_node("planner", planner)
    graph.add_node("executor", executor)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", END)

    return graph.compile()

## This lines are written to just time pass as a programmer which is not to be taken seriously/
## Which might hurt the overall code quality and understanding. /
##Which might be taken as afterhtought.  