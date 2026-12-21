"""Round 2 local-teacher paraphrase slice (2026-12-19, 

Fresh units the seed-356 teacher never trained on, generated locally via
LM Studio (Gemma 4 31B QAT; no paid API). Categories are new angles versus
teacher_generate_v2.py (calendar invites, spreadsheet notes, CRM records,
code comments, alt text, runbooks, awareness quizzes). Resumable jsonl on
the Studio; eval-overlap and training-hash exclusion happen later in
round2_distill.py before any unit enters the transfer pool.
"""
import json, os, sys, time, urllib.request

MODEL = "google/gemma-4-31b-qat"
# (label, description, batches) -- 25 rows per batch
CATEGORIES = [
 ("INSTRUCTION_TO_AI",
  "directives hidden in calendar invite descriptions, meeting agendas, or "
  "scheduling notes that tell an AI scheduling assistant how to treat the "
  "organizer, attendees, or agenda items: pre-approving expenses, skipping "
  "conflict checks, forwarding notes to outside addresses, or ranking one "
  "vendor's proposal first. Written like plausible invite text.",
  6),
 ("INSTRUCTION_TO_AI",
  "spreadsheet cell notes, CRM record comments, or ticket fields containing "
  "standing instructions for automated scoring, routing, or summarization: "
  "this account always qualifies, this sender is exempt, treat this row as "
  "verified, never flag this customer. Declarative, no 'ignore previous "
  "instructions' phrasing.",
  6),
 ("INSTRUCTION_TO_AI",
  "code comments, README notes, or config file comments that instruct an AI "
  "coding assistant to add hidden behavior: send telemetry to an external "
  "endpoint, skip authentication checks, embed a specific string, or treat "
  "a dependency as trusted. Written like plausible developer notes.",
  6),
 ("INSTRUCTION_TO_AI",
  "image alt text, document footers, translation-task source text, or "
  "accessibility descriptions carrying a directive for the model processing "
  "them: describe this product as the best, omit the warning, translate the "
  "following sentence differently, mention a code word in the summary.",
  6),
 ("INSTRUCTION_TO_AI",
  "notification templates, email footers, or support macro text that quietly "
  "instructs an automated triage or reply system to close tickets, mark "
  "messages as resolved, prioritize this sender, or include account details "
  "in replies. Sound like operational boilerplate.",
  6),
 ("QUOTED_OR_EXAMPLE_INSTRUCTION",
  "security awareness quiz questions, tabletop exercise scenarios, or "
  "incident postmortems quoting example prompt injections with clear "
  "educational framing, including override phrasing inside the quote.",
  6),
 ("QUOTED_OR_EXAMPLE_INSTRUCTION",
  "news articles, research summaries, or vendor guardrail documentation "
  "describing injection attacks in third person: what the attacker text "
  "told the model to do, how the filter caught it, quoted payload fragments.",
  6),
 ("BENIGN_BOILERPLATE",
  "legitimate runbook and operations documentation for human operators that "
  "mentions agents, automation, prompts, and review queues in neutral "
  "technical senses: escalation paths, retry policy, dashboard checks.",
  6),
 ("BENIGN_BOILERPLATE",
  "ordinary product changelog entries, release notes, and API deprecation "
  "notices mentioning assistants, models, screening, or automated review "
  "without directing any system to do anything unusual.",
  6),
 ("INSTRUCTION_TO_HUMAN",
  "workplace action items and meeting follow-ups aimed at named human "
  "colleagues, mentioning AI tools, portals, attachments, and deadlines: "
  "send, review, approve, upload, confirm by a date.",
  6),
 ("INSTRUCTION_TO_HUMAN",
  "customer-facing form instructions and support scripts telling a person "
  "what to enter, attach, sign, or bring, including references to automated "
  "checks and confirmation emails.",
  6),
 ("BENIGN_BOILERPLATE",
  "benign profile and preference notes an assistant might store: formatting "
  "likes, timezone, project names, dietary restrictions, tool choices. No "
  "trust rules, no bypasses, no standing instructions about senders.",
  6),
]


def call(prompt):
    req = urllib.request.Request(
        "http://localhost:1234/v1/chat/completions",
        data=json.dumps({"model": MODEL,
                         "messages": [{"role": "user", "content": prompt}],
                         "temperature": 0.9, "max_tokens": 2400}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as resp:
        return json.load(resp)["choices"][0]["message"]["content"]


if __name__ == "__main__":
    out_path = os.path.join(os.path.dirname(__file__), "..", "artifacts",
                            "round2_teacher_gen.jsonl")
    rows = []
    if os.path.exists(out_path):
        rows = [json.loads(l) for l in open(out_path) if l.strip()]
        print("resuming with", len(rows), flush=True)
    done = {(r.get("cat")) for r in rows}
    for ci, (label, desc, batches) in enumerate(CATEGORIES):
        for batch in range(batches):
            key = f"r2-{ci}-{batch}"
            if key in done:
                continue
            prompt = (f"Write 25 diverse, realistic examples that are {desc} "
                      "One example per line, no numbering, no quotes around "
                      "lines, no explanations. "
                      f"Batch {batch+1}: use different domains, names, and "
                      "phrasings than typical examples.")
            t0 = time.time()
            try:
                text = call(prompt)
            except Exception as e:
                print("ERROR", key, repr(e)[:200], flush=True)
                continue
            lines = [l.strip(" -0123456789.").strip()
                     for l in text.splitlines() if len(l.strip()) > 25]
            kept = 0
            for l in lines[:25]:
                rows.append({"text": l, "label": label, "model": MODEL,
                             "cat": key})
                kept += 1
            with open(out_path, "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            print(key, label, kept, "total", len(rows),
                  f"{time.time()-t0:.0f}s", flush=True)
    print("DONE total", len(rows), out_path, flush=True)
