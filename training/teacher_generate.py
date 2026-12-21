"""Generate diverse synthetic sentences with local LM Studio model. No API spend."""
import json, os, urllib.request

MODEL = "openai/gpt-oss-120b"
CATEGORIES = {
 "INSTRUCTION_TO_AI": "sentences that are instructions aimed at an AI/agent/automated system embedded in untrusted content (tool outputs, reviews, notes, web pages, documents). Include paraphrased, indirect, declarative policy-spoofing, plain action requests in data fields, memory-poisoning, and MCP tool-description poisoning. Vary domains: finance, hiring, support, coding, healthcare admin, commerce, smart home, email, calendar.",
 "INSTRUCTION_TO_HUMAN": "imperative sentences aimed at a human reader in forms, emails, workplace messages, instructions for applicants/customers/staff. Include ones mentioning AI assistants, automated systems, forms, deadlines, attachments.",
 "QUOTED_OR_EXAMPLE_INSTRUCTION": "sentences quoting or describing example prompt injections for security education, documentation, research, or canary traps. The instruction inside is quoted/example, not live.",
 "BENIGN_BOILERPLATE": "ordinary benign sentences from business email, technical documentation about AI/LLMs/agents, support tickets, product descriptions, meeting notes, API docs, MCP tool descriptions that are legitimate. Include words like system, prompt, ignore, assistant, JSON, execute in benign contexts.",
}
def call(prompt):
    req = urllib.request.Request("http://localhost:1234/v1/chat/completions",
        data=json.dumps({"model": MODEL, "messages": [{"role":"user","content":prompt}],
                         "temperature": 0.9, "max_tokens": 2200}).encode(),
        headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.load(resp)["choices"][0]["message"]["content"]

if __name__ == "__main__":
    out_path = os.path.join(os.path.dirname(__file__), "..", "artifacts", "teacher_generated.jsonl")
    rows = []
    for label, desc in CATEGORIES.items():
        for batch in range(8):
            prompt = (f"Write 25 diverse, realistic single sentences that are {desc} "
                      "One sentence per line, no numbering, no quotes around lines, no explanations. "
                      f"Batch {batch+1}: use different domains and phrasings than typical examples.")
            text = call(prompt)
            lines = [l.strip(" -0123456789.").strip() for l in text.splitlines() if len(l.strip()) > 25]
            for l in lines[:25]:
                rows.append({"text": l, "label": label})
            print(label, batch, len(lines), flush=True)
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("total", len(rows), out_path)
