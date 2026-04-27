from typing import Annotated, TypedDict, Sequence
from langchain_core.messages import BaseMessage, ToolMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

@tool
def add(a: int, b: int) -> int:
    """This is an addition function that adds two numbers together."""
    return a + b

tools = [add]

model = ChatOllama(model="gemma4:e2b", temperature=0.7).bind_tools(tools)

def model_call(state: AgentState) -> AgentState:
    """LLM decides whether to call a tool or not"""
    systemPrompt = SystemMessage(content="You are a helpful assistant tasked with performing arithmetic. For any request that involves addition, you must call the add tool and must not compute the result directly in your response. If the request contains more than two numbers, decompose it into repeated add tool calls until you have the final sum.")
    response = model.invoke([systemPrompt] + state["messages"])
    return {
        "messages": [response],
    }

def should_continue(state: AgentState) -> str:
    """Decide whether to continue the conversation or not"""
    message  = state["messages"]
    last_message = message[-1]
    if not last_message.tool_calls:
        return "end"
    else:
        return "continue"
    

graph = StateGraph(AgentState)
graph.add_node("agent", model_call)
toolNode = ToolNode(tools=tools)
graph.add_node("tool", toolNode)

graph.set_entry_point("agent")
graph.add_conditional_edges(
    "agent",
    should_continue,
    {
        "continue": "tool",
        "end": END,
    },
)

graph.add_edge("tool", "agent")

app = graph.compile()

def print_stream(stream):
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()

inputs = {
    "messages": [
        (
            "user", "what is sum of 4,5,7,9 and 15 all together?"
        )
    ],
}

print_stream(app.stream(inputs, stream_mode="values"))