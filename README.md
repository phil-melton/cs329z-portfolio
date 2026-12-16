# CS329Z Portfolio: Engineering AI Agents

Hands-on builds from my self-study of Stanford's [CS329Z: Engineering AI Agents](https://cs329z.stanford.edu/) (Fall 2026). I worked through the public lectures, slides and readings. Each lab is built from scratch first, before any framework, and is measured instead of eyeballed.

The commit history is the timeline: every lab is committed as I build it, with its results.

## Progress log

| Lesson | Topic | Build | Result headline | Completed |
|---|---|---|---|---|
| 01 | Foundations & landscape | [`lab01-agent-loop`](lab01-agent-loop/) — ReAct loop from scratch, reliability measured over 10 runs | _in progress_ | |

## How each lab is organized

```
labNN-name/
  README.md      what I built, design choices and why, results table (accuracy, cost, latency), what I'd change
  *.py           the code
  results/       raw run logs
```

## Stack

Python, the OpenAI-compatible chat API (Gemini free tier or local Ollama), and no agent frameworks until Lesson 5.
