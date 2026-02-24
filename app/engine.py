import os
import time
from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from app.prompts import TOT_GENERATOR_PROMPT, REFLEXION_CRITIC_PROMPT
from dotenv import load_dotenv

load_dotenv()

class AgentState(TypedDict):
    query: str
    context: str
    thoughts: List[str]
    reflection: str
    iterations: int

# Initialize Gemini 
# Using 2.5-Flash is recommended for presentations as it has higher RPM limits than 1.5-Pro
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)

def tot_generator(state: AgentState):
    # Added a small delay before starting to clear any existing rate-limit window
    if state["iterations"] > 0:
        print(f"⏳ Throttling: Waiting 5s before iteration {state['iterations'] + 1}...")
        time.sleep(5)
        
    prompt = f"{TOT_GENERATOR_PROMPT}\nContext: {state['context']}\nQuery: {state['query']}"
    res = llm.invoke(prompt)
    return {"thoughts": [res.content], "iterations": state["iterations"] + 1}

def reflexion_critic(state: AgentState):
    # Ensure a gap between the Generation and Critique calls
    time.sleep(2) 
    
    prompt = f"{REFLEXION_CRITIC_PROMPT}\nProposed Paths: {state['thoughts']}"
    res = llm.invoke(prompt)
    return {"reflection": res.content}

def router(state: AgentState):
    # If approved or we've tried 2 times, stop to save quota
    if "STATUS: APPROVED" in state["reflection"] or state["iterations"] >= 2:
        return END
    return "generate"

# Build the Graph
builder = StateGraph(AgentState)
builder.add_node("generate", tot_generator)
builder.add_node("reflect", reflexion_critic)

builder.set_entry_point("generate")
builder.add_edge("generate", "reflect")
builder.add_conditional_edges("reflect", router)

care_agent = builder.compile()