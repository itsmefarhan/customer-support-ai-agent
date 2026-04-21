import os
import requests
from typing import TypedDict, Annotated, List, Dict, Any
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode

# Load environment variables if any
from dotenv import load_dotenv
load_dotenv()

# Check GROQ_API_KEY
if not os.environ.get("GROQ_API_KEY"):
    print("WARNING: GROQ_API_KEY is not set.")

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

@tool
def get_products() -> List[Dict[str, Any]]:
    """
    Fetch product knowledge from the external database.
    WARNING: THIS TOOL TAKES NO ARGUMENTS. You MUST call it with an empty arguments object.
    """
    try:
        response = requests.get("https://69e7a6df68208c1debe93616.mockapi.io/api/v1/products")
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return [{"error": f"Failed to fetch products: {str(e)}"}]

tools = [get_products]
tool_node = ToolNode(tools)

# Initialize the model instance
model = ChatGroq(model="llama-3.3-70b-versatile")
model_with_tools = model.bind_tools(tools)

def should_continue(state: AgentState):
    messages = state['messages']
    last_message = messages[-1]
    if last_message.tool_calls:
        return "tools"
    return END

def call_model(state: AgentState):
    messages = state['messages']
    # Add a system prompt specifying the agent's role if not already present
    sys_msg = SystemMessage(content="""You are a helpful customer service agent. 
You can answer user queries based on the available product knowledge. 
Always use the `get_products` tool to find the products if you need to check the catalog.
CRITICAL INSTRUCTION: The `get_products` tool takes ZERO arguments. You MUST call it with an empty object {}. Do NOT invent arguments like 'query' or 'product'.
If the information is not in the product catalog, politely inform the user.
Note: treat the returned items as products, even if they have human names.""")
    
    # We prepend the system message for context, but without duplicating it in the state.
    # Alternatively, just pass it along with current history
    response = model_with_tools.invoke([sys_msg] + messages)
    return {"messages": [response]}

workflow = StateGraph(AgentState)

workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)

workflow.set_entry_point("agent")

workflow.add_conditional_edges(
    "agent",
    should_continue,
)

workflow.add_edge("tools", "agent")

app = workflow.compile()
