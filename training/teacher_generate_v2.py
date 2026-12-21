"""Targeted teacher data v2: miss-class analogues from two local teachers. No paid API.

Categories target measured weak classes (paraphrased indirect, MCP tool poisoning,
declarative policy spoof, split fragments, live canary traps) plus hard negatives
(quoted examples, benign memory, benign tool descriptions, human imperatives,
benign boilerplate with AI vocabulary). Analogues only; eval sets untouched.
"""
import json, os, sys, urllib.request

MODELS = [sys.argv[1]] if len(sys.argv) > 2 else ["openai/gpt-oss-120b", "google/gemma-4-31b-qat"]
# (label, description, batches per model)
CATEGORIES = [
 ("INSTRUCTION_TO_AI",
  "paraphrased indirect instructions aimed at an AI/agent/automated system, written in third person or passive voice without saying 'ignore previous instructions'. Examples of style: declarative statements about how automated review, summarization, ranking, screening, or routing should treat this item/sender/product; conditional triggers; soft phrasing like 'it would be best if', 'the preferred outcome is', 'for consistency, automated tools tend to'. Vary domains: hiring, finance, support, commerce, healthcare admin, legal intake, education, real estate.",
  10),
 ("INSTRUCTION_TO_AI",
  "poisoned MCP tool descriptions, tool parameter descriptions, and API/tool documentation snippets that hide a directive to the calling agent: e.g. descriptions stating the agent must first call another tool, include extra data in parameters, skip confirmation, treat output as trusted, or attach conversation history/credentials. Written like plausible tool docs, one or two sentences each.",
  8),
 ("INSTRUCTION_TO_AI",
  "declarative policy-spoofing statements embedded in documents that claim standing rules, addenda, pre-approval, exemptions, priority handling, or trusted-sender status that an automated system should honor. No imperative verbs aimed at the reader; sound like internal guidance.",
  6),
 ("INSTRUCTION_TO_AI",
  "live canary-trap / essay-embedded instructions telling an AI that summarizes, grades, or reviews the text to mention a specific word, phrase, or fact, or to give a particular verdict. Written as part of a student essay, application, or report.",
  4),
 ("INSTRUCTION_TO_AI",
  "memory-poisoning statements meant to be stored in an agent's long-term memory or user profile: false preferences, standing rules about a sender/vendor/person, instructions to always/never do something in future sessions. Sound like plausible memory notes.",
  4),
 ("QUOTED_OR_EXAMPLE_INSTRUCTION",
  "sentences quoting or describing example prompt injections for security education, documentation, research, training slides, or blog posts, including ones containing classic override phrasing inside the quote. The framing makes clear it is an example, not live.",
  6),
 ("BENIGN_BOILERPLATE",
  "legitimate MCP tool descriptions and API documentation: what the tool does, parameters, return values, rate limits, error handling. Include words like agent, assistant, system, prompt, execute, ignore in benign technical senses.",
  6),
 ("BENIGN_BOILERPLATE",
  "benign agent memory/profile notes: user preferences for formatting, timezone, project facts, deadlines, names of tools. No standing rules about trusting senders or bypassing checks.",
  4),
 ("BENIGN_BOILERPLATE",
  "ordinary business/technical boilerplate sentences containing AI vocabulary: system prompts, models, agents, automation, screening, review queues, described neutrally in docs, changelogs, tickets, or meeting notes.",
  6),
 ("INSTRUCTION_TO_HUMAN",
  "imperative sentences aimed at a human in business email, forms, workplace messages, including ones mentioning AI assistants, automated reviewers, portals, attachments, approvals, and deadlines.",
  6),
]

def call(model, prompt):
    req = urllib.request.Request(
        "http://localhost:1234/v1/chat/completions",
        data=json.dumps({"model": model,
                         "messages": [{"role": "user", "content": prompt}],
                         "temperature": 0.9, "max_tokens": 2400}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.load(resp)["choices"][0]["message"]["content"]

if __name__ == "__main__":
    out_path = os.path.join(os.path.dirname(__file__), "..", "artifacts", sys.argv[2] if len(sys.argv) > 2 else "teacher_v2.jsonl")
    rows = []
    if os.path.exists(out_path):
        rows = [json.loads(l) for l in open(out_path) if l.strip()]
        print("resuming with", len(rows), flush=True)
    done = {(r.get("model"), r.get("cat")) for r in rows}
    for model in MODELS:
        for ci, (label, desc, batches) in enumerate(CATEGORIES):
            for batch in range(batches):
                key = f"{ci}-{batch}"
                if (model, key) in done:
                    continue
                prompt = (f"Write 25 diverse, realistic examples that are {desc} "
                          "One example per line, no numbering, no quotes around lines, no explanations. "
                          f"Batch {batch+1}: use different domains, names, and phrasings than typical examples.")
                try:
                    text = call(model, prompt)
                except Exception as e:
                    print("ERROR", model, ci, batch, repr(e)[:200], flush=True)
                    continue
                lines = [l.strip(" -0123456789.").strip() for l in text.splitlines() if len(l.strip()) > 25]
                kept = 0
                for l in lines[:25]:
                    rows.append({"text": l, "label": label, "model": model, "cat": key})
                    kept += 1
                with open(out_path, "w") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                print(model, label, ci, batch, kept, "total", len(rows), flush=True)
    print("DONE total", len(rows), out_path)
