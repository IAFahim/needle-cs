# Needle #100: beam tail admission

The result to protect: a malformed captured trace must not be reported as a decoder divergence.

Start at `99d33922` and apply the three earlier proof patches in order: paired rank coverage, terminal continuity, producer bounds. Save that shell file as `baseline.sh`, apply `beam-tail-admission.patch.txt`, and save the result alongside it as `candidate.sh`. Copy `beam-tail-admission-replay.py.txt` to the same directory and pass the directory to it: `python3 beam-tail-admission-replay.py.txt .`.

The replay extracts and executes the full `tail_trace` Bash function for both versions. Its dotnet command and outer stage-output inputs are stubs; the tail parser, count, AWK checks and accept/reject path are real. The four inert layers apply to exact source; bash syntax passes. The count is of captured Bash text, not arbitrary process bytes (Bash command substitution discards NUL bytes). Step 000 is anchored to SHA-256 of an empty token span; no later parent key is assumed.

Across widths 5 and 6: 18 previously accepted plants refused, eight valid controls retained byte-identically, eight existing rejection controls still rejected. Independent Astra Ultra review reproduced the receipt and 18 additional text controls. This is an offline diagnostic, not a CPU diagnosis or a hosted/native pass. The production branch and all workflows stay unchanged.
