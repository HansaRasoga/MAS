
import streamlit as st
import concurrent.futures
from typing import TypedDict
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END

# ── LLM ──────────────────────────────────────────────────────────────────────
@st.cache_resource
def get_llm():
    return ChatOllama(
        model="gemma3:4b",
        temperature=0.2,
        num_predict=300,
        num_ctx=2048,
        num_thread=8,
        repeat_penalty=1.1,
    )

# ── State ─────────────────────────────────────────────────────────────────────
class MissionState(TypedDict):
    report: str
    isr_output: str
    cyber_output: str
    logistics_output: str
    threat_output: str
    planner_output: str
    governance_output: str
    commander_brief: str

# ── Agents ────────────────────────────────────────────────────────────────────
def run_agent(role, task):
    llm = get_llm()
    prompt = (
        f"You are {role}.\n\nContext:\n{task}\n\n"
        "Reply in military briefing style. Cover:\n"
        "1. Findings  2. Confidence (0-100)  3. Concerns  4. Recommendation\n"
        "Be concise."
    )
    return llm.invoke(prompt).content

def isr_agent(state):
    return {"isr_output": run_agent("ISR Intelligence Officer", state["report"])}

def cyber_agent(state):
    return {"cyber_output": run_agent("Cyber Intelligence Officer", state["report"])}

def logistics_agent(state):
    prompt = (
        f"Mission Report:\n{state['report']}\n\n"
        "Assume current operational readiness.\n"
        "Assess: fuel, supply chain, mobility, medical readiness.\n"
        "Identify logistics risks."
    )
    return {"logistics_output": run_agent("Logistics Officer", prompt)}

def parallel_first_layer(state):
    llm = get_llm()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        f1 = ex.submit(isr_agent, state)
        f2 = ex.submit(cyber_agent, state)
        f3 = ex.submit(logistics_agent, state)
        return {**f1.result(), **f2.result(), **f3.result()}

def threat_agent(state):
    llm = get_llm()
    prompt = (
        f"You are Threat Assessment Officer.\n\n"
        f"ISR:\n{state['isr_output']}\n\n"
        f"Cyber:\n{state['cyber_output']}\n\n"
        f"Logistics:\n{state['logistics_output']}\n\n"
        "Rate threat: GREEN / YELLOW / ORANGE / RED. Explain. Give confidence score."
    )
    return {"threat_output": llm.invoke(prompt).content}

def planner_agent(state):
    llm = get_llm()
    prompt = (
        f"You are Mission Planning Officer.\n\nThreat:\n{state['threat_output']}\n\n"
        "Generate 3 Courses of Action. For each: Objective, Benefits, Risks, Resources."
    )
    return {"planner_output": llm.invoke(prompt).content}

def debate_agent(state):
    llm = get_llm()
    prompt = (
        f"Internal review.\nISR:\n{state['isr_output']}\nCyber:\n{state['cyber_output']}\n"
        f"Threat:\n{state['threat_output']}\nPlan:\n{state['planner_output']}\n\n"
        "1. Agreements  2. Disagreements  3. Missing evidence  4. Revised conclusions"
    )
    result = llm.invoke(prompt).content
    return {"planner_output": state["planner_output"] + "\n\nDEBATE REVIEW\n\n" + result}

def governance_agent(state):
    llm = get_llm()
    prompt = (
        f"You are Governance & Compliance Officer.\n\nReview:\n{state['planner_output']}\n\n"
        "Check: policy compliance, civilian impact, escalation risk, ethical concerns.\n"
        "Output: APPROVED or REQUIRES HUMAN REVIEW. Explain."
    )
    return {"governance_output": llm.invoke(prompt).content}

def commander_agent(state):
    llm = get_llm()
    prompt = (
        f"Generate Executive Commander Brief.\n\n"
        f"Report:\n{state['report']}\nISR:\n{state['isr_output']}\n"
        f"Cyber:\n{state['cyber_output']}\nLogistics:\n{state['logistics_output']}\n"
        f"Threat:\n{state['threat_output']}\nPlan:\n{state['planner_output']}\n"
        f"Governance:\n{state['governance_output']}\n\n"
        "Format: Situation Summary | Threat Level | Recommended COAs | Risks | Confidence | Required Human Decisions"
    )
    return {"commander_brief": llm.invoke(prompt).content}

# ── Graph ─────────────────────────────────────────────────────────────────────
@st.cache_resource
def build_graph():
    b = StateGraph(MissionState)
    b.add_node("parallel_intel", parallel_first_layer)
    b.add_node("threat",     threat_agent)
    b.add_node("planner",    planner_agent)
    b.add_node("debate",     debate_agent)
    b.add_node("governance", governance_agent)
    b.add_node("commander",  commander_agent)
    b.set_entry_point("parallel_intel")
    b.add_edge("parallel_intel", "threat")
    b.add_edge("threat",     "planner")
    b.add_edge("planner",    "debate")
    b.add_edge("debate",     "governance")
    b.add_edge("governance", "commander")
    b.add_edge("commander",  END)
    return b.compile()

# ── UI ────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Joint Operations Center", layout="wide")
st.title("🛡️ Agentic AI Joint Operations Center")

report = st.text_area(
    "Mission Intelligence",
    height=300,
    placeholder="Enter mission intelligence report...",
)

if st.button("🚀 Run Analysis", disabled=not report.strip()):
    graph = build_graph()
    STAGES = ["parallel_intel", "threat", "planner", "debate", "governance", "commander"]
    STAGE_LABELS = {
        "parallel_intel": "ISR + Cyber + Logistics (parallel)",
        "threat": "Threat Assessment",
        "planner": "Mission Planning",
        "debate": "Debate Review",
        "governance": "Governance",
        "commander": "Commander Brief",
    }

    progress = st.progress(0)
    status   = st.empty()
    result   = {}

    with st.spinner("Running multi-agent analysis pipeline..."):
        for i, step in enumerate(graph.stream({"report": report})):
            node_name = list(step.keys())[0]
            result.update(step[node_name])
            status.text(f"✅ Done: {STAGE_LABELS.get(node_name, node_name)}")
            progress.progress((i + 1) / len(STAGES))

    status.empty()
    progress.empty()
    st.success("✅ Analysis complete!")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📡 ISR")
        st.write(result.get("isr_output", ""))
        st.subheader("💻 Cyber")
        st.write(result.get("cyber_output", ""))
        st.subheader("🚛 Logistics")
        st.write(result.get("logistics_output", ""))
    with col2:
        st.subheader("⚠️ Threat Assessment")
        st.write(result.get("threat_output", ""))
        st.subheader("📋 Mission Planning + Debate")
        st.write(result.get("planner_output", ""))
        st.subheader("⚖️ Governance")
        st.write(result.get("governance_output", ""))

    st.subheader("🎖️ Commander Brief")
    st.info(result.get("commander_brief", ""))

    decision = st.radio("Commander Decision", ["Approve", "Reject"])
    st.write("Decision:", decision)
