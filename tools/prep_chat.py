#!/usr/bin/env python3
"""Turn an UltraChat-style parquet (column `messages`: list of {role, content}) into LFM3 chat-template text,
one conversation per <|startoftext|>, for llama-tokenize. Data text never forms special tokens.

usage: python -I prep_chat.py in.parquet out.txt max_conversations
"""
import sys

import pyarrow.parquet as pq

src, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
tbl = pq.read_table(src, columns=["messages"])
msgs = tbl.column("messages").to_pylist()
w = 0
with open(out, "w", encoding="utf-8") as f:
    for conv in msgs:
        if w >= n:
            break
        if not conv or conv[0].get("role") != "user":
            continue
        parts = ["<|startoftext|>"]
        for m in conv:
            role = m.get("role")
            if role not in ("user", "assistant"):
                continue
            text = str(m.get("content", "")).replace("<|", "< |")[:4000]
            parts.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")
        f.write("".join(parts))
        w += 1
print(f"{len(msgs)} conversations in file; wrote {w}")
