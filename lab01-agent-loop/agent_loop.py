"""
CS329Z self-study · Lab 01 · Build the agent loop from scratch (no frameworks)

Goal: a ReAct-style loop. The model thinks, calls a tool, sees the result
(observation), and repeats until it answers or hits a step cap.

Rules of the lab:
  * Write every TODO yourself first. Bring the code to the tutor session for review.
  * Hints ladder: nudge -> pointed hint -> partial snippet -> full solution. You choose.

Setup (one backend is enough; both speak the OpenAI chat-completions format):
  pip install openai

  Gemini free tier (recommended):
    1. Get a key at https://aistudio.google.com  (free, rate-limited)
    2. export GEMINI_API_KEY=...
    3. BACKEND = "gemini"

  Ollama (offline, free, needs RAM):
    1. Install from https://ollama.com, then:  ollama pull qwen3:8b
    2. BACKEND = "ollama"

  python lab01_agent_loop.py
"""

import json
import os
import time
from pathlib import Path
from openai import OpenAI

BACKEND = "gemini"   # "gemini" or "ollama"  <- the one-line switch

CONFIGS = {
    "gemini": dict(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                   api_key=os.environ.get("GEMINI_API_KEY", ""),
                   model="gemini-3.8-flash"),
    "ollama": dict(base_url="http://localhost:11434/v1",
                   api_key="ollama",            # Ollama ignores it, the SDK requires one
                   model="qwen3:8b"),           # any tool-capable local model
}
print(f"Using {BACKEND} backend with model {CONFIGS[BACKEND]['model']}")
cfg = CONFIGS[BACKEND]
client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"])
MODEL = cfg["model"]
MAX_STEPS = 10   # saturation / fuse: caps damage when the loop never converges

# ---------------------------------------------------------------------------
# 1. Tools: plain Python functions + JSON schemas the model sees
# ---------------------------------------------------------------------------

def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression safely.
    TODO: eval() on model output is a security hole (Lesson 17 foreshadowing).
          Restrict it: e.g. parse with the `ast` module and allow only numbers and + - * / ** ( ).
    """
    try: 
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"


def read_file(path: str) -> str:
    """Return a text file's contents from within the current working directory."""
    root = Path.cwd()
    try:
        target = (root / Path(path).expanduser()).resolve()
        if not target.is_relative_to(root):
            return "Error: Cannot read files outside the project working directory."
        return target.read_text()
    except FileNotFoundError:
        return f"Error: File '{path}' not found."
    except (OSError, RuntimeError, ValueError):
        return f"Error: Cannot read file '{path}'."


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate an arithmetic expression and return the numeric result.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "e.g. '(3+4)*2'"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function", 
        "function":{
            "name": "read_file",
            "description": "Read a text file within the project working directory.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "The path to the file to read"}},
                "required": ["path"],
            },
        }
    }
]

TOOL_FUNCS = {"calculator": calculator, "read_file": read_file}


# ---------------------------------------------------------------------------
# 2. The loop: think -> act -> observe
# ---------------------------------------------------------------------------

def run_agent(task: str, verbose: bool = True) -> dict:
    """Run one episode. Return a record you can analyze:
    {"answer": str | None, "steps": int, "input_tokens": int, "output_tokens": int, "seconds": float}
    """
    messages = [{"role": "user", "content": task}]
    record = {"answer": None, "steps": 0, "input_tokens": 0, "output_tokens": 0}
    t0 = time.time()

    for step in range(MAX_STEPS):
        record["steps"] = step + 1
        # TODO (a): resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
        #           msg = resp.choices[0].message
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
        msg = resp.choices[0].message
        # TODO (b): add resp.usage.prompt_tokens / completion_tokens to the record
        if resp.usage is not None:
            record["input_tokens"] += resp.usage.prompt_tokens # record the number of tokens used in the prompt
            record["output_tokens"] += resp.usage.completion_tokens # record the number of tokens used in the completion
        # TODO (c): append the assistant turn to messages (msg.model_dump(exclude_none=True) works)
        messages.append(msg.model_dump(exclude_none=True)) # append the assistant's message to the conversation history
        # TODO (d): if not msg.tool_calls: store msg.content as the answer and break
        if not msg.tool_calls:
            record["answer"] = msg.content
            break

        # TODO (e): for each call in msg.tool_calls:
        #               args = json.loads(call.function.arguments)
        #               result = TOOL_FUNCS[call.function.name](**args)
        #               append {"role": "tool", "tool_call_id": call.id, "content": result}  <- the observation
        if verbose:
            print(f"Step {step + 1}:")
            print(f"Thought: {msg.content}")
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments)
            result = TOOL_FUNCS[call.function.name](**args)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
            if verbose:
                print(f"Tool called: {call.function.name} with arguments {args}")
                print(f"Result: {result}")
        # TODO (f): if verbose, print one readable trace line per step (thought / tool / result)
        if verbose:
            print("-" * 40)


    record["seconds"] = round(time.time() - t0, 2)
    return record


# ---------------------------------------------------------------------------
# 3. Measure, don't eyeball
# ---------------------------------------------------------------------------

def evaluate(task: str, expected: str, n_runs: int = 10):
    """TODO: run the task n_runs times; count how many answers contain `expected`.
    Report: success rate, mean steps, mean tokens, mean seconds.
    Then estimate per-step success p from success rate S and mean steps n:  p ~= S ** (1/n).
    Does the p^n model fit? Where does its independence assumption break?
    """
    success_count = 0
    total_steps = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_seconds = 0.0

    for _ in range(n_runs):
        record = run_agent(task, verbose=False)
        total_steps += record["steps"]
        total_input_tokens += record["input_tokens"]
        total_output_tokens += record["output_tokens"]
        total_seconds += record["seconds"]

        if expected in (record["answer"] or ""):
            success_count += 1

    mean_steps = total_steps / n_runs
    mean_input_tokens = total_input_tokens / n_runs
    mean_output_tokens = total_output_tokens / n_runs
    mean_seconds = total_seconds / n_runs

    print(f"Success rate: {success_count}/{n_runs}")
    print(f"Mean steps: {mean_steps:.2f}")
    print(f"Mean input tokens: {mean_input_tokens:.2f}")
    print(f"Mean output tokens: {mean_output_tokens:.2f}")
    print(f"Mean seconds: {mean_seconds:.2f}")

    return {
        "success_rate": success_count / n_runs,
        "mean_steps": mean_steps,
        "mean_input_tokens": mean_input_tokens,
        "mean_output_tokens": mean_output_tokens,
        "mean_seconds": mean_seconds,
    }



if __name__ == "__main__":
    with open("numbers.txt", "w") as f:
        f.write("12.5\n7.25\n30\n4.75\n15.5\n")
    TASK = "Read numbers.txt and tell me the mean and the sample standard deviation of the numbers."
    print(run_agent(TASK))
    # evaluate(TASK, expected="14")   # mean is 14.0; work out the std by hand to check the agent

# STRETCH: write `run_workflow(task)` with NO loop: one call to read, one fixed computation,
# one call to phrase the answer. Compare success, cost, and latency with the agent.
