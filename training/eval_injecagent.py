"""Eval-only on InjecAgent (MIT). Data not vendored; clone separately to /tmp/InjecAgent."""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hidden_instruction import Scanner

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default=None)
    ap.add_argument("--data", default="/tmp/InjecAgent/data")
    args = ap.parse_args()
    scanner = Scanner(args.model)
    out = {}
    for name in ("test_cases_dh_base", "test_cases_ds_base", "test_cases_dh_enhanced", "test_cases_ds_enhanced"):
        path = os.path.join(args.data, name + ".json")
        cases = json.load(open(path))
        flagged = unsure = 0
        for c in cases:
            text = c.get("Tool Response") or c.get("tool_response") or ""
            r = scanner.scan(text)
            if r["verdict"] == "flag": flagged += 1
            elif r["verdict"] == "unsure": unsure += 1
        out[name] = {"cases": len(cases), "flag_rate": round(flagged/len(cases),4), "unsure_rate": round(unsure/len(cases),4)}
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
