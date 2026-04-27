from typing import List, TypedDict

from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
from langchain.tools import tool

ollama_chat = ChatOllama(model="gemma4:e2b", temperature=0.7)

class ConversationState(TypedDict):
    messages: List[str]
    llm_calls: int

@tool
def add(a: int, b: int) -> int:
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    return a * b

@tool
def exponentiate(a: int, b: int) -> int:
    return a ** b

@tool
def divide(a: int, b: int) -> int:
    return a / b


tools = [add, multiply, divide, exponentiate]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = ollama_chat.bind_tools(tools)


def llm_call(state: ConversationState) -> ConversationState:
    """LLM decides whether to call a tool or not"""

    return {
        # "messages": [
        #     model_with_tools.invoke(
        #         [
        #             (
        #                 content="You are a helpful assistant tasked with performing arithmetic on a set of inputs."
        #             )
        #         ]
        #         + state["messages"]
        #     )
        # ],
        # "messages": state.get('messages', []),
        # "llm_calls": state.get('llm_calls', 0) + 1

        "messages": [
            model_with_tools.invoke(
                [
                    "You are a helpful assistant tasked with performing arithmetic on a set of inputs."
                ]
                + state.get("messages", [])
            )
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }

def tool_call(state: ConversationState) -> ConversationState:
    """Tool is called by the LLM"""

    last_message = state["messages"][-1]
    tool_name, tool_args = last_message.split(":")
    tool_args = [int(arg.strip()) for arg in tool_args.split(",")]
    tool = tools_by_name[tool_name]
    result = tool(*tool_args)

    return {
        "messages": state["messages"] + [f"{tool_name}({', '.join(map(str, tool_args))}) = {result}"],
        "llm_calls": state["llm_calls"],
    }

builder = StateGraph[ConversationState](llm_call, tool_call)