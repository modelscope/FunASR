"""Load one local recording into LangChain and find passages by keyword."""

import argparse
from pathlib import Path
from typing import Iterator

import soundfile as sf
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_core.tools import tool


class FunASRLoader(BaseLoader):
    """Yield one document per speech region. Reuse the same model across files."""

    def __init__(self, path, model):
        self.path = Path(path)
        self.model = model

    def lazy_load(self) -> Iterator[Document]:
        audio, rate = sf.read(self.path, dtype="float32", always_2d=True)
        if not len(audio):
            return
        (result,) = self.model.generate(
            input=audio.mean(axis=1),
            fs=rate,
            language="auto",
            use_itn=True,
            sentence_timestamp="vad",
        )
        regions = result.get("sentence_info")
        if not regions and result.get("text", "").strip():
            raise ValueError("Missing speech regions. Use SenseVoiceSmall with fsmn-vad.")
        for region in regions or []:
            text = region["text"].strip()
            if text:
                yield Document(
                    page_content=text,
                    metadata={
                        "source": self.path.name,
                        "start_ms": int(region["start"]),
                        "end_ms": int(region["end"]),
                    },
                )


def make_search_tool(documents):
    """Bind the tool to an application-selected transcript."""
    passages = list(documents)

    @tool
    def search_recording(query: str) -> list[dict]:
        """Find up to five speech regions containing a literal phrase, ignoring case."""
        phrase = query.strip().casefold()
        if not phrase:
            return []
        matches = []
        for doc in passages:
            if phrase in doc.page_content.casefold():
                matches.append({"text": doc.page_content, **doc.metadata})
                if len(matches) == 5:
                    break
        return matches

    return search_recording


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, help="Local recording (default: English demo)")
    parser.add_argument("--query", help="Phrase to find (default: show all passages)")
    parser.add_argument("--model", default="iic/SenseVoiceSmall", help="SenseVoiceSmall ID or directory")
    parser.add_argument("--vad-model", default="fsmn-vad", help="FSMN-VAD ID or directory")
    parser.add_argument("--hub", choices=["ms", "hf"], default="ms")
    args = parser.parse_args()
    if args.audio and not args.audio.is_file():
        parser.error(f"Local file not found: {args.audio}")

    from funasr import AutoModel

    model = AutoModel(
        model=args.model,
        vad_model=args.vad_model,
        hub=args.hub,
        device="cpu",
        disable_update=True,
        disable_pbar=True,
    )
    path = args.audio or Path(model.model_path) / "example" / "en.mp3"
    if not path.is_file():
        parser.error("Missing example/en.mp3. Pass --audio with your own recording.")
    docs = FunASRLoader(path, model).load()
    if not docs:
        print("No speech detected.")
    elif args.query is None:
        for doc in docs:
            print(doc.metadata, doc.page_content)
    else:
        hits = make_search_tool(docs).invoke({"query": args.query})
        if not hits:
            print("No matching passage. Omit --query to check the transcript.")
        for hit in hits:
            print(f"{hit['source']} [{hit['start_ms']}–{hit['end_ms']} ms] {hit['text']}")


if __name__ == "__main__":
    main()
