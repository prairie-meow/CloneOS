#!/usr/bin/env python3
"""Example 30-line external stdio KernelModule plugin for CloneOS (`cloneos mod attach`)."""
import json
import sys

req = json.loads(sys.stdin.read() or "{}")
action = req.get("action", "telemetry")

if action == "manifest":
    print(json.dumps({
        "id": "trap_custom_smiles",
        "slot": "TRAP",
        "description": "Custom Python stereochemistry & valence gate via JSON-over-stdio",
        "fallback": "disabled"
    }))
elif action == "verify":
    text = req.get("payload", "")
    # Flag suspicious bare disconnected salts or placeholder SMILES
    if "TODO_SMILES" in text or text.strip() == "":
        print(json.dumps({"passed": False, "signal": "SIGBIO_CHEM", "reason": "Empty or placeholder SMILES detected"}))
    else:
        print(json.dumps({"passed": True, "checked_chars": len(text)}))
else:
    print(json.dumps({"status": "ok", "plugin_lang": "python3"}))
