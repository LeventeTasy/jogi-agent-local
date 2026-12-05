import configparser
from datetime import datetime
from pathlib import Path
from crewai import Agent, Task
import yaml
from crewai_tools import PDFSearchTool
import jsonschema
import os
import torch
from laya import Router
import json
import base64
import firebase_admin
from firebase_admin import credentials, firestore
from jogi_agent.tools.PDFReader import PDFFullTextReaderTool
from clm import CLMClient, Choice, Noul, Score
from crewai import LLM
import os

import numpy as np
import onnxruntime as ort

from scipy.special import softmax
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

def get_config():
    config = configparser.ConfigParser()
    current_dir = Path(__file__).parent

    config_path = current_dir / 'config/config.ini'
    read_files = config.read(config_path)

    if not read_files:
        raise Exception(f"Config is not found at the location of {config_path}")
    else:
        is_verbose = config.getboolean('crewai', 'VERBOSE_ENABLED')
        is_deep_analysis_enabled = config.getboolean('crewai', 'DEEP_ANALYSIS_ENABLED')
        return {
            "is_verbose": is_verbose,
            "is_deep_analysis_enabled": is_deep_analysis_enabled
        }

def initialize_firebase():
    firebase_credentials_base64= os.environ['FIREBASE_CREDENTIALS_BASE64']

    creditials_json = base64.b64decode(firebase_credentials_base64).decode('utf-8')

    credentials_dict = json.loads(creditials_json)
    cred = credentials.Certificate(credentials_dict)

    if not firebase_admin._apps:
        firebase_admin.initialize_app(cred)

    return firestore.client()

def format_history_for_prompt(history: list[dict[str, str]], max_turns: int = 5) -> str:
    if not history:
        return "Nincs korábbi előzmény."

    recent_history = history[-max_turns * 2:]

    formatted_turns = []
    for turn in recent_history:
        role = turn["role"]
        content = turn["content"].strip()
        formatted_turns.append(f"### {role}:\n{content}")

    return "\n\n".join(formatted_turns)

def init_deep_analysis(is_verbose: bool):
    BASE_DIR = Path(__file__).resolve().parent

    with open(BASE_DIR / "config" / "pre_flow_agents.yaml", "r", encoding='UTF-8') as f:
        agents_config = yaml.safe_load(f)

    with open(BASE_DIR / "config" / "pre_flow_tasks.yaml", "r", encoding='UTF-8') as f:
        tasks_config = yaml.safe_load(f)

    da_agent = Agent(
        config=agents_config["deep_analyst"],
        verbose=is_verbose
    )

    return tasks_config, da_agent

def run_deep_analysis(tasks_config, question: str, formatted_history: str, da_agent: Agent, pdf_txt: str = ""):
    # format: topic, history
    tasks_config["deep_analysis_feladat"]["description"] = tasks_config["deep_analysis_feladat"][
        "description"].format(
        topic=question,
        history=formatted_history,
        pfd_text = pdf_txt
    )

    da_task = Task(
        config=tasks_config["deep_analysis_feladat"],
        agent=da_agent
    )

    # run deep analysis
    return str(da_task.execute_sync())

def run_pdf_agent(question: str, is_verbose: bool):
    BASE_DIR = Path(__file__).resolve().parent

    with open(BASE_DIR / "config" / "pre_flow_agents.yaml", "r", encoding='UTF-8') as f:
        agents_config = yaml.safe_load(f)

    with open(BASE_DIR / "config" / "pre_flow_tasks.yaml", "r", encoding='UTF-8') as f:
        tasks_config = yaml.safe_load(f)

    tasks_config["jogi_pdf_beolvasasi_feladat"]["description"] = tasks_config["jogi_pdf_beolvasasi_feladat"][
        "description"].format(
        topic=question
    )

    agens = Agent(
        config=agents_config["jogi_pdf_reader"],
        verbose=is_verbose,
        tools = [PDFFullTextReaderTool()]
    )

    pdf_read_task = Task(
        config=tasks_config["jogi_pdf_beolvasasi_feladat"],
        agent=agens
    )

    return str(pdf_read_task.execute_sync())

def ask_clm_choice(state: str, instructions: str, criteria: dict[str, str], client = CLMClient()):
    r = client.system_one(
        state=state,
        questions={
            "question1": Choice(instructions=(instructions),
                                 criteria=criteria)
        }
    )

    return r.answers["question1"]

def ask_llm(system: str, question: str):
    llm = LLM(model=os.getenv("MODEL"))

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]

    return llm.call(messages)

def ask_clm_llm_choice(state: str, instructions: str, criteria: dict[str, str], system: str, client = CLMClient(), prob: float = 0.5):
    r = ask_clm_choice(state, instructions, criteria, client)

    if r.confidence < prob:
        print(f"Confidence: {r.confidence}, using LLM")
        return {"is_llm": True, "resp": ask_llm(system, state)}
    else:
        return {"is_llm": False, "resp": r}

def ask_laya_choice(state: str, instructions: str, criteria: dict[str, str], router = Router()):
    questions = {
        "class": {"type": "choice", "instructions": instructions,
                  "criteria": criteria
                  }
    }
    result = router.predict(state, questions)
    return result["answers"]["class"]

def ask_laya_llm_choice(state: str, instructions: str, criteria: dict[str, str], system: str, router = Router(), prob: float = 0.5):
    r = ask_laya_choice(state, instructions, criteria, router)
    conf = abs(r["answer_confidence"]-(1-r["answer_confidence"]))

    if conf < prob:
        print(f"Confidence: {conf}, using LLM")
        return {"is_llm": True, "resp": ask_llm(system, state)}
    else:
        return {"is_llm": False, "resp": r}

def classify_onnx(question, labels):
    REPO = "Horizon-Labs/multilingual-zeroshot-base"

    model_path = hf_hub_download(repo_id=REPO, filename="onnx/model_quantized.onnx")
    tokenizer = AutoTokenizer.from_pretrained(REPO)

    session = ort.InferenceSession(model_path,providers=["CPUExecutionProvider"])
    class_names = list(labels.keys())
    labels = list(labels.values())

    hypotheses = [f"This example is {label}." for label in labels]
    inputs = tokenizer([question] * len(labels),hypotheses,padding=True,truncation=True,return_tensors="np")

    feed = {item.name: inputs[item.name] for item in session.get_inputs() if item.name in inputs}
    logits = session.run(None, feed)[0]
    entailment_scores = logits[:, 1]

    scores = softmax(entailment_scores)
    best = int(np.argmax(scores))
    class_scores = {class_names[i]: float(scores[i]) for i in range(len(class_names))}

    return (class_names[best], float(scores[best]), class_scores)