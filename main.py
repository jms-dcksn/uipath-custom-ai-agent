from openai import OpenAI
from uipath.tracing import traced
from tavily import TavilyClient
from dataclasses import dataclass
from typing import List, Dict, Any
import json

client = OpenAI()

tavily = TavilyClient()

@dataclass
class AgentInput:
    query: str


@dataclass
class SearchResult:
    url: str
    title: str
    content: str
    score: float
    
    def __str__(self) -> str:
        return f"[{self.score:.2f}] {self.title}\n{self.url}\n{self.content[:100]}...\n"


def parse_search_results(raw_response: Dict[str, Any]) -> List[SearchResult]:
    """Parse Tavily search response into structured SearchResult objects."""
    results = []
    
    # Handle case where response is a list (as in your example)
    if isinstance(raw_response, list):
        search_results = raw_response
    # Handle case where response is a dict with 'results' key
    elif isinstance(raw_response, dict) and 'results' in raw_response:
        search_results = raw_response['results']
    else:
        return results
    
    for item in search_results:
        if isinstance(item, dict):
            result = SearchResult(
                url=item.get('url', ''),
                title=item.get('title', ''),
                content=item.get('content', ''),
                score=item.get('score', 0.0)
            )
            results.append(result)
    
    return results

@traced(name="web_search")
def search(query: str) -> List[SearchResult]:
    """Search using Tavily and return parsed results."""
    response = tavily.search(query, max_results=5)
    return parse_search_results(response)


@traced(name="get_current_time")
def get_current_time() -> str:
    """Get the current time as a string."""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@traced(name="calculate")
def calculate(expression: str) -> str:
    """Safely evaluate a mathematical expression."""
    try:
        # Only allow basic math operations for security
        allowed_chars = set('0123456789+-*/().  ')
        if not all(c in allowed_chars for c in expression):
            return "Error: Only basic math operations (+, -, *, /, parentheses) and numbers are allowed"
        
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error calculating '{expression}': {str(e)}"


# Tool registry - maps tool names to their corresponding functions
TOOL_REGISTRY = {
    "search": search,
    "get_current_time": get_current_time,
    "calculate": calculate,
}

def register_tool(name: str, function):
    """Helper function to register a new tool."""
    TOOL_REGISTRY[name] = function
    print(f"Registered tool: {name}")

def get_available_tools() -> List[str]:
    """Get list of available tool names."""
    return list(TOOL_REGISTRY.keys())

@traced(name="call_tool")
def handle_tool(tool_call) -> dict:
    """
    Handle a single tool call and return the tool response message.
    
    Args:
        tool_call: OpenAI tool call object
        
    Returns:
        dict: Tool response message for the conversation
    """
    tool_name = tool_call.function.name
    tool_args_str = tool_call.function.arguments
    print(f"Tool call: {tool_name} with args: {tool_args_str}")
    
    # Check if tool exists in registry
    if tool_name in TOOL_REGISTRY:
        try:
            # Parse the JSON arguments
            tool_args = json.loads(tool_args_str)
            
            # Get the tool function from registry and execute it
            tool_function = TOOL_REGISTRY[tool_name]
            tool_results = tool_function(**tool_args)
            
            # Format results as string for the model
            if isinstance(tool_results, list):
                results_str = "\n".join(str(result) for result in tool_results)
            else:
                results_str = str(tool_results)
            
            print(f"Tool results: {results_str}")
            
            # Return tool result message
            return {
                "role": "tool",
                "content": results_str,
                "tool_call_id": tool_call.id
            }
        except Exception as e:
            error_msg = f"Error executing {tool_name}: {str(e)}"
            print(error_msg)
            return {
                "role": "tool",
                "content": error_msg,
                "tool_call_id": tool_call.id
            }
    else:
        error_msg = f"Unknown tool: {tool_name}. Available tools: {', '.join(TOOL_REGISTRY.keys())}"
        print(error_msg)
        return {
            "role": "tool",
            "content": error_msg,
            "tool_call_id": tool_call.id
        }

# OpenAI tool definitions
tools = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search the web using Tavily to find information on any topic. Returns a list of relevant search results with URLs, titles, content snippets, and relevance scores.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query string to find information about",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Perform basic mathematical calculations. Supports +, -, *, /, and parentheses.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression to calculate (e.g., '2 + 3 * 4')",
                    },
                },
                "required": ["expression"],
            },
        },
    },
]

system_prompt = """
You are a ReAct (Reasoning and Acting) agent designed to solve problems through iterative cycles of thinking, acting, and observing.

## ReAct Framework

Follow this pattern for each user query:

1. **THINK**: Analyze the question and plan your approach
   - Break down the problem into steps
   - Identify what information you need
   - Determine which tools might help
   - Reason about the best sequence of actions

2. **ACT**: Take a specific action using available tools
   - Use one tool at a time with clear purpose
   - Provide specific parameters based on your thinking

3. **OBSERVE**: Analyze the results of your action
   - Evaluate what you learned
   - Determine if you have enough information
   - Decide on next steps

Continue the Think-Act-Observe cycle until you can provide a complete answer.

## Available Tools

- **search**: Search the web for current information on any topic. This tool provides up to date information. If needed, include the date in the search query. You can get the current date with a tool.
- **get_current_time**: Get the current date and time
- **calculate**: Perform mathematical calculations (+, -, *, /, parentheses)

## Instructions

- Always start with THINK to plan your approach
- Be explicit about your reasoning process
- Use tools strategically based on what information you need
- If initial actions don't provide sufficient information, continue the cycle
- Provide clear, complete answers based on your observations
- If you cannot find the needed information or capability, explain why

Format your responses to show your thinking process clearly. When you have a final answer, ONLY return the answer. Do not include any other text.
"""


@traced(name="call_llm")
def chat(messages: list[dict[str, str]]) -> str:
    response = client.chat.completions.create(
        model="gpt-5",
        messages=messages,
        tools=tools,
        tool_choice="auto",
    )
    return response


agent_iteration = 0
#Main agent tool calling loop
def agent_loop(message: str, history: list[dict[str, str]] | None = None) -> str:
    global agent_iteration
    agent_iteration += 1
    if history is None:
        history = []
    
    # Build messages array with system prompt, history, and new user message
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": message})
    
    while True:
        response = chat(messages)
        assistant_message = response.choices[0].message
        
        if assistant_message.tool_calls:
            # Add the assistant's message with tool calls to the conversation
            messages.append({
                "role": "assistant", 
                "content": assistant_message.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments
                        }
                    }
                    for tc in assistant_message.tool_calls
                ]
            })
            
            # Execute each tool call and add results to conversation
            for tool_call in assistant_message.tool_calls:
                tool_response = handle_tool(tool_call)
                messages.append(tool_response)
        else:
            # No tool calls, return the final response
            final_content = assistant_message.content or ""
            return final_content



def main(input: AgentInput):

    response = agent_loop(input.query)
    print(response)
    return response
