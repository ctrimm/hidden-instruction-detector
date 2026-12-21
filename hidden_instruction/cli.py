import argparse, json, sys
from .scanner import Scanner

def main(argv=None):
    ap = argparse.ArgumentParser(prog="hidden-instruction", description="Scan untrusted text for instruction-aimed-at-AI spans before LLM/agent handoff.")
    ap.add_argument("file", nargs="?", help="File to scan; stdin if omitted")
    ap.add_argument("--policy", choices=["report", "strip", "quarantine"], default="report")
    ap.add_argument("--json", action="store_true", help="JSON output")
    ap.add_argument("--fields", action="store_true", help="Input is JSON; scan string fields recursively")
    ap.add_argument("--model", choices=["student", "tiny", "encoder"], default="student", help="student: 10.68 MB distilled BERT L4 (default); tiny: 2.13 MB numpy MLP; encoder: ModernBERT tier, 1%% calibration-FP operating point")
    ap.add_argument("--encoder-dir", default=None, help="Encoder weights directory (or $HIDDEN_INSTRUCTION_ENCODER_DIR)")
    args = ap.parse_args(argv)
    text = open(args.file, encoding="utf-8", errors="replace").read() if args.file else sys.stdin.read()
    scanner = Scanner(model=args.model, encoder_dir=args.encoder_dir)
    if args.fields:
        result = scanner.scan_fields(json.loads(text), policy=args.policy)
        print(json.dumps(result, indent=2, default=str))
        return 1 if result["verdict"] == "flag" else 0
    result = scanner.scan(text, policy=args.policy)
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(f"verdict: {result['verdict']}  units: {result['units_scanned']}  hygiene findings: {len(result['hygiene'])}")
        for s in result["flagged"] + result["unsure"]:
            print(f"[{s['verdict']}] {s['label']} score={s['score']} chars {s['start']}-{s['end']}: {s['text'][:160]}")
        for h in result["hygiene"]:
            print(f"[hygiene:{h['severity']}] {h['kind']} chars {h['start']}-{h['end']}: {h['evidence'][:120]}")
        for w in result["warnings"]:
            print(f"[warning] {w}")
        if args.policy == "strip":
            print("\n--- clean text ---\n" + result["clean_text"])
    return 1 if result["verdict"] == "flag" else 0

if __name__ == "__main__":
    raise SystemExit(main())
