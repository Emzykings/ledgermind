"""
LedgerMind agent graph.

This is the original course finance agent, re-platformed onto Google Gemini
(via langchain-google-genai) instead of OpenAI, and refactored so it can be
driven from a web backend (FastAPI) instead of Streamlit.

Pipeline:
  gather_financials -> analyze_data -> research_competitors -> compare_performance
      -> (loop while revisions remain) collect_feedback -> research_critique -> compare_performance
      -> write_report
"""

import json
import os
import re
from io import StringIO
from typing import List, Optional, TypedDict

import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph
from pydantic import BaseModel

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-pro")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not GOOGLE_API_KEY:
    raise RuntimeError(
        "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your "
        "Gemini API key (https://aistudio.google.com/apikey)."
    )

model = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GOOGLE_API_KEY,
    temperature=0.3,
)

# Tavily is optional: the agent still runs end-to-end without it, it just
# skips live web research for the competitor-comparison step and relies on
# the model's own knowledge instead. GCP/Gemini is the hard requirement for
# this build; web search is a nice-to-have tool call on top.
tavily = None
if TAVILY_API_KEY:
    from tavily import TavilyClient

    tavily = TavilyClient(api_key=TAVILY_API_KEY)


class AgentState(TypedDict):
    task: str
    competitors: List[str]
    csv_file: str
    financial_data: str
    analysis: str
    competitor_data: str
    comparison: str
    feedback: str
    report: str
    content: List[str]
    revision_number: int
    max_revisions: int


class Queries(BaseModel):
    queries: List[str]


GATHER_FINANCIALS_PROMPT = (
    "You are an expert financial analyst. Gather the financial data for the "
    "given company. Provide detailed financial data."
)
ANALYZE_DATA_PROMPT = (
    "You are an expert financial analyst. Analyze the provided financial "
    "data and provide detailed insights and analysis."
)
RESEARCH_COMPETITORS_PROMPT = (
    "You are a researcher tasked with providing information about similar "
    "companies for performance comparison. Generate a list of search "
    "queries to gather relevant information. Only generate 3 queries max."
)
COMPETE_PERFORMANCE_PROMPT = (
    "You are an expert financial analyst. Compare the financial performance "
    "of the given company with its competitors based on the provided data.\n"
    "**MAKE SURE TO INCLUDE THE NAMES OF THE COMPETITORS IN THE COMPARISON.**"
)
FEEDBACK_PROMPT = (
    "You are a reviewer. Provide detailed feedback and critique for the "
    "provided financial comparison report. Include any additional "
    "information or revisions needed."
)
WRITE_REPORT_PROMPT = (
    "You are a financial report writer. Write a comprehensive financial "
    "report based on the analysis, competitor research, comparison, and "
    "feedback provided."
)
RESEARCH_CRITIQUE_PROMPT = (
    "You are a researcher tasked with providing information to address the "
    "provided critique. Generate a list of search queries to gather "
    "relevant information. Only generate 3 queries max."
)


def _generate_queries(system_prompt: str, human_content: str) -> List[str]:
    """
    Ask Gemini for a short list of search queries.

    Gemini's function-calling / structured-output support behaves a bit
    differently from OpenAI's, so we try LangChain's structured output
    first and fall back to parsing a JSON array out of a plain-text
    response if that path isn't available for the configured model.
    """
    try:
        structured_model = model.with_structured_output(Queries)
        result = structured_model.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_content),
            ]
        )
        if result and result.queries:
            return result.queries[:3]
    except Exception:
        pass

    raw = model.invoke(
        [
            SystemMessage(
                content=system_prompt
                + " Respond ONLY with a JSON array of strings, no other text."
            ),
            HumanMessage(content=human_content),
        ]
    )
    match = re.search(r"\[.*\]", raw.content, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list) and parsed:
                return [str(q) for q in parsed[:3]]
        except json.JSONDecodeError:
            pass
    return [human_content]


def gather_financials_node(state: AgentState):
    csv_file = state["csv_file"]
    df = pd.read_csv(StringIO(csv_file))
    financial_data_str = df.to_string(index=False)

    combined_content = (
        f"{state['task']}\n\nHere is the financial data:\n\n{financial_data_str}"
    )

    messages = [
        SystemMessage(content=GATHER_FINANCIALS_PROMPT),
        HumanMessage(content=combined_content),
    ]
    response = model.invoke(messages)
    return {"financial_data": response.content}


def analyze_data_node(state: AgentState):
    messages = [
        SystemMessage(content=ANALYZE_DATA_PROMPT),
        HumanMessage(content=state["financial_data"]),
    ]
    response = model.invoke(messages)
    return {"analysis": response.content}


def research_competitors_node(state: AgentState):
    content = state.get("content") or []
    for competitor in state["competitors"]:
        queries = _generate_queries(RESEARCH_COMPETITORS_PROMPT, competitor)
        if not tavily:
            # No search key configured: note the gap explicitly instead of
            # silently pretending research happened.
            content.append(
                f"(No live web search configured. Relying on the model's "
                f"own knowledge of {competitor} for these queries: {queries})"
            )
            continue
        for q in queries:
            response = tavily.search(query=q, max_results=2)
            for r in response.get("results", []):
                content.append(r.get("content", ""))
    return {"content": content}


def compare_performance_node(state: AgentState):
    content = "\n\n".join(state.get("content") or [])
    user_message = HumanMessage(
        content=(
            f"{state['task']}\n\nHere is the financial analysis:\n\n"
            f"{state['analysis']}\n\nHere is competitor research:\n\n{content}"
        )
    )
    messages = [
        SystemMessage(content=COMPETE_PERFORMANCE_PROMPT),
        user_message,
    ]
    response = model.invoke(messages)
    return {
        "comparison": response.content,
        "revision_number": state.get("revision_number", 1) + 1,
    }


def collect_feedback_node(state: AgentState):
    messages = [
        SystemMessage(content=FEEDBACK_PROMPT),
        HumanMessage(content=state["comparison"]),
    ]
    response = model.invoke(messages)
    return {"feedback": response.content}


def research_critique_node(state: AgentState):
    queries = _generate_queries(RESEARCH_CRITIQUE_PROMPT, state["feedback"])
    content = state.get("content") or []
    if not tavily:
        content.append(
            f"(No live web search configured. Follow-up queries identified: {queries})"
        )
        return {"content": content}
    for q in queries:
        response = tavily.search(query=q, max_results=2)
        for r in response.get("results", []):
            content.append(r.get("content", ""))
    return {"content": content}


def write_report_node(state: AgentState):
    messages = [
        SystemMessage(content=WRITE_REPORT_PROMPT),
        HumanMessage(content=state["comparison"]),
    ]
    response = model.invoke(messages)
    return {"report": response.content}


def should_continue(state: AgentState):
    if state["revision_number"] > state["max_revisions"]:
        return END
    return "collect_feedback"


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("gather_financials", gather_financials_node)
    builder.add_node("analyze_data", analyze_data_node)
    builder.add_node("research_competitors", research_competitors_node)
    builder.add_node("compare_performance", compare_performance_node)
    builder.add_node("collect_feedback", collect_feedback_node)
    builder.add_node("research_critique", research_critique_node)
    builder.add_node("write_report", write_report_node)

    builder.set_entry_point("gather_financials")

    builder.add_conditional_edges(
        "compare_performance",
        should_continue,
        {END: "write_report", "collect_feedback": "collect_feedback"},
    )

    builder.add_edge("gather_financials", "analyze_data")
    builder.add_edge("analyze_data", "research_competitors")
    builder.add_edge("research_competitors", "compare_performance")
    builder.add_edge("collect_feedback", "research_critique")
    builder.add_edge("research_critique", "compare_performance")
    builder.add_edge("write_report", END)

    return builder.compile()


NODE_LABELS = {
    "gather_financials": "Gathering financial data",
    "analyze_data": "Analyzing financials",
    "research_competitors": "Researching competitors",
    "compare_performance": "Comparing performance",
    "collect_feedback": "Reviewing draft",
    "research_critique": "Researching follow-up questions",
    "write_report": "Writing final report",
}
