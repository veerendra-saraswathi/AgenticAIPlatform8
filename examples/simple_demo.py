from platform8.runtime.langgraph_flow import build_graph
from platform8.tools.kernel_executor_tool import KernelExecutorTool

def main():
    kernel_tool = KernelExecutorTool()

    graph = build_graph(kernel_tool)

    result = graph.invoke({
        "goal": "Explain what an agentic AI platform is in one sentence."
    })

    print("\n=== FINAL RESULT ===")
    print(result)

if __name__ == "__main__":
    main()
