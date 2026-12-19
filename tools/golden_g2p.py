import os
import sys
import types

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.modules.setdefault("torch", types.ModuleType("torch"))
stub = types.ModuleType("transformers")
stub.BartForConditionalGeneration = object
sys.modules["transformers"] = stub

from misaki import en


def main():
    source = os.path.join(root, "tests", "Needle.Tests", "Fixtures", "g2p_corpus.txt")
    for british, name in ((False, "g2p_us.tsv"), (True, "g2p_gb.tsv")):
        g2p = en.G2P(trf=False, british=british, fallback=lambda token: (None, None), unk="")
        lines = []
        for text in open(source, encoding="utf-8"):
            text = " ".join(text.split())
            if text:
                lines.append(text + "\t" + g2p(text)[0])
        open(os.path.join(root, "tests", "Needle.Tests", "Fixtures", name), "w", encoding="utf-8").write("\n".join(lines) + "\n")
        print(f"{name}: {len(lines)} lines")


if __name__ == "__main__":
    main()
