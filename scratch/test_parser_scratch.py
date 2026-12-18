"""Scratch test for StreamingSentenceParser."""
import re
from typing import List, Tuple, Optional


class StreamingSentenceParser:
    """Incremental, boundary-aware streaming sentence parser.

    Buffers incoming text tokens, filters internal thinking (<think>...</think>),
    and splits on genuine sentence terminators (. ! ?) while preserving abbreviations,
    decimal numbers, version identifiers, and technical filenames.
    """

    ABBREVIATIONS = {
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "eg", "e.g",
        "ie", "i.e", "fig", "al", "inc", "ltd", "co", "corp", "no", "vol",
        "dept", "approx", "est", "min", "sec"
    }

    def __init__(self):
        self._raw_buffer: str = ""
        self._clean_buffer: str = ""
        self._in_think: bool = False
        self._thinking_text: str = ""
        self._all_user_text: str = ""

    def feed(self, chunk: str) -> List[str]:
        """Feeds a token chunk into the parser and returns newly completed sentences."""
        if not chunk:
            return []

        self._raw_buffer += chunk
        self._process_thinking()

        sentences: List[str] = []
        while True:
            sentence, remaining = self._extract_next_sentence(self._clean_buffer, is_final=False)
            if sentence is not None:
                cleaned = sentence.strip()
                if cleaned:
                    sentences.append(cleaned)
                    self._all_user_text += (" " if self._all_user_text else "") + cleaned
                self._clean_buffer = remaining
            else:
                break

        return sentences

    def flush(self) -> List[str]:
        """Flushes any remaining text in the buffer as the final sentence."""
        self._process_thinking()
        sentences: List[str] = []
        sentence, remaining = self._extract_next_sentence(self._clean_buffer, is_final=True)
        if sentence is not None:
            cleaned = sentence.strip()
            if cleaned:
                sentences.append(cleaned)
                self._all_user_text += (" " if self._all_user_text else "") + cleaned
        self._clean_buffer = ""
        self._raw_buffer = ""
        return sentences

    def get_thinking(self) -> str:
        """Returns all collected internal thinking text."""
        return self._thinking_text.strip()

    def get_full_user_text(self) -> str:
        """Returns all emitted user-facing text combined."""
        return self._all_user_text.strip()

    def _process_thinking(self) -> None:
        """Extracts and strips <think>...</think> tags incrementally from _raw_buffer."""
        while self._raw_buffer:
            if not self._in_think:
                think_start = self._raw_buffer.find("<think>")
                if think_start != -1:
                    # User text before <think>
                    self._clean_buffer += self._raw_buffer[:think_start]
                    self._raw_buffer = self._raw_buffer[think_start + len("<think>"):]
                    self._in_think = True
                else:
                    # Check if buffer ends with a partial opening tag, e.g. "<th", "<think"
                    partial_match = False
                    for i in range(1, len("<think>")):
                        if self._raw_buffer.endswith("<think>"[:i]):
                            self._clean_buffer += self._raw_buffer[:-i]
                            self._raw_buffer = self._raw_buffer[-i:]
                            partial_match = True
                            break
                    if not partial_match:
                        self._clean_buffer += self._raw_buffer
                        self._raw_buffer = ""
            else:
                think_end = self._raw_buffer.find("</think>")
                if think_end != -1:
                    # Thinking content inside
                    self._thinking_text += self._raw_buffer[:think_end]
                    self._raw_buffer = self._raw_buffer[think_end + len("</think>"):]
                    self._in_think = False
                else:
                    # Partial closing tag check, e.g. "</th"
                    partial_match = False
                    for i in range(1, len("</think>")):
                        if self._raw_buffer.endswith("</think>"[:i]):
                            self._thinking_text += self._raw_buffer[:-i]
                            self._raw_buffer = self._raw_buffer[-i:]
                            partial_match = True
                            break
                    if not partial_match:
                        self._thinking_text += self._raw_buffer
                        self._raw_buffer = ""

    def _extract_next_sentence(self, text: str, is_final: bool = False) -> Tuple[Optional[str], str]:
        """Finds the first valid sentence boundary in text."""
        if not text:
            return None, ""

        i = 0
        n = len(text)
        while i < n:
            char = text[i]
            if char in ".!?":
                # Consume consecutive punctuation like '...', '?!', '!!'
                j = i
                while j < n and text[j] in ".!?":
                    j += 1
                punct_str = text[i:j]

                # Check if decimal number: e.g. "3.14" or "0.01"
                if punct_str == "." and i > 0 and j < n:
                    if text[i - 1].isdigit() and text[j].isdigit():
                        i = j
                        continue

                # Check if code/filename/extension: e.g. "config.py" or "model.transcribe"
                if punct_str == "." and i > 0 and j < n:
                    if text[i - 1].isalnum() and (text[j].isalnum() or text[j] == "_") and not text[j].isspace():
                        # Verify it's not preceded by space like "Dr. Watson"
                        # If immediately flanked by alphanumeric without space, treat as token identifier
                        i = j
                        continue

                # Check abbreviation: extract preceding word
                preceding = text[:i].split()
                if preceding:
                    last_word = preceding[-1].lower().strip("()[]\"'").rstrip(".")
                    if last_word in self.ABBREVIATIONS or (len(last_word) == 1 and last_word.isalpha()):
                        i = j
                        continue

                # Check quotes/closing brackets following punctuation: e.g. 'He said, "No!"'
                k = j
                while k < n and text[k] in "\"'`)]}":
                    k += 1

                # If followed by whitespace or end of text
                if k == n:
                    if is_final:
                        return text[:k], ""
                    else:
                        # Wait for next token to confirm boundary
                        return None, text
                elif text[k].isspace():
                    # Valid sentence boundary found!
                    sentence = text[:k]
                    remaining = text[k:].lstrip()
                    return sentence, remaining

                i = k
            else:
                i += 1

        if is_final and text.strip():
            return text, ""
        return None, text


if __name__ == "__main__":
    parser = StreamingSentenceParser()
    chunks = [
        "Hello Dr. ", "Smith! ", "The temperature is 98.6 ", "degrees. ",
        "<think>Checking file", " system...</think>", "Please view config.py and audio.py now."
    ]
    all_sentences = []
    for c in chunks:
        res = parser.feed(c)
        if res:
            all_sentences.extend(res)
            print(f"Emitted on chunk '{c}': {res}")
    flushed = parser.flush()
    if flushed:
        all_sentences.extend(flushed)
        print(f"Emitted on flush: {flushed}")

    print("\nTotal sentences:")
    for idx, s in enumerate(all_sentences, 1):
        print(f"  {idx}: {s}")
    print("\nThinking captured:", repr(parser.get_thinking()))
