"""LLM, vocabulary, grammar, and pipeline logic."""

import json
import sys
from typing import List, Dict, Any, Callable, Tuple, TYPE_CHECKING
from .models import FunctionDef, PromptItem, CallResult

if TYPE_CHECKING:
    from .grammar.base import Matcher


# ============================================================================
# LLM WRAPPER
# ============================================================================

class LLM:
    """Minimal LLM wrapper."""

    def __init__(self, model_name: str):
        """Load model."""
        try:
            from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]
            self._model = Small_LLM_Model(model_name)
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")

    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        tensor = self._model.encode(text)
        ids = tensor.tolist()
        if ids and isinstance(ids[0], list):
            return [int(x) for x in ids[0]]
        return [int(x) for x in ids]

    def logits(self, input_ids: List[int]) -> List[float]:
        """Get next-token logits."""
        raw = self._model.get_logits_from_input_ids(input_ids)
        return [float(x) for x in raw]

    def vocab_path(self) -> str:
        """Get vocab file path."""
        return str(self._model.get_path_to_vocab_file())


# ============================================================================
# VOCABULARY
# ============================================================================

class Vocab:
    """Token vocabulary."""

    def __init__(self, token_to_id: Dict[str, int]):
        """Initialize vocabulary."""
        byte_decoder = self._byte_decoder()
        self.id_to_text: Dict[int, str] = {}
        self.first_char_index: Dict[str, List[int]] = {}

        for token, token_id in token_to_id.items():
            text = self._decode_token(token, byte_decoder)
            if not text:
                continue
            self.id_to_text[token_id] = text
            self.first_char_index.setdefault(text[0], []).append(token_id)

    @staticmethod
    def _byte_decoder() -> Dict[str, int]:
        """GPT-2 byte-to-unicode mapping."""
        printable = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        codes = printable[:]
        extra = 0
        for byte in range(256):
            if byte not in printable:
                printable.append(byte)
                codes.append(256 + extra)
                extra += 1
        mapping = {chr(code): byte for byte, code in zip(printable, codes)}
        return mapping

    @staticmethod
    def _decode_token(token: str, byte_decoder: Dict[str, int]) -> str:
        """Decode token string to text."""
        try:
            raw = bytes(byte_decoder[ch] for ch in token)
        except KeyError:
            return ""
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return ""

    @classmethod
    def from_file(cls, path: str) -> "Vocab":
        """Load vocab from file."""
        with open(path, "r", encoding="utf-8") as f:
            token_to_id = json.load(f)
        if not isinstance(token_to_id, dict):
            raise ValueError("Vocab must be a JSON object")
        return cls(token_to_id)


# ============================================================================
# GRAMMAR & CONSTRAINED DECODING
# ============================================================================

def _import_grammar() -> tuple:
    """Dynamically import grammar module."""
    from .grammar.base import Matcher
    from .grammar.choice import ChoiceMatcher
    from .grammar.json_schema import build_object_matcher
    return Matcher, ChoiceMatcher, build_object_matcher


def constrained_generate(
    logits_fn: Callable,
    prefix_ids: List[int],
    grammar: "Matcher",
    vocab: Vocab,
    max_tokens: int = 128,
) -> Tuple[str, bool]:
    """Generate text constrained by grammar."""
    _CANDIDATE_CHARS = tuple(chr(c) for c in range(0x20, 0x7F))

    generated_ids: List[int] = []
    text_parts: List[str] = []
    state = grammar

    for _ in range(max_tokens):
        if state.is_complete():
            return "".join(text_parts), True

        # Find allowed tokens
        allowed: Dict[int, Any] = {}
        for ch in _CANDIDATE_CHARS:
            if state.consume(ch) is None:
                continue
            for token_id in vocab.first_char_index.get(ch, []):
                next_state = state.consume_str(vocab.id_to_text[token_id])
                if next_state is not None:
                    allowed[token_id] = next_state

        if not allowed:
            break

        # Pick best token
        logits = logits_fn(prefix_ids + generated_ids)
        best_id = max(allowed, key=lambda tid: logits[tid])
        generated_ids.append(best_id)
        text_parts.append(vocab.id_to_text[best_id])
        state = allowed[best_id]

    return "".join(text_parts), state.is_complete()


# ============================================================================
# PIPELINE
# ============================================================================

def selection_prompt(functions: List[FunctionDef], request: str) -> str:
    """Build prompt for function selection."""
    lines = [
        "You are a function router. Choose the single function that best "
        "answers the user request.",
        "Respond with only the function name.",
        "",
        "Functions:",
    ]
    for fn in functions:
        lines.append(f"- {fn.name}: {fn.description}")
    lines.append("")
    lines.append(f'User request: "{request}"')
    lines.append("Function name: ")
    return "\n".join(lines)


def arguments_prompt(fn: FunctionDef, request: str) -> str:
    """Build prompt for argument extraction."""
    params = ", ".join(
        f"{name} ({spec.type})" for name, spec in fn.parameters.items()
    )
    lines = [
        f"Extract the arguments for {fn.name} from the user request.",
        f"Description: {fn.description}",
        f"Parameters: {params if params else '(none)'}",
        "Respond with only a JSON object of the arguments.",
        "",
        f'User request: "{request}"',
        "JSON arguments: ",
    ]
    return "\n".join(lines)


def select_function(
    model: LLM,
    vocab: Vocab,
    functions: List[FunctionDef],
    request: str,
) -> FunctionDef:
    """Select function using constrained decoding."""
    _, ChoiceMatcher, _ = _import_grammar()

    names = [fn.name for fn in functions]
    grammar = ChoiceMatcher(names)
    prefix = model.encode(selection_prompt(functions, request))
    text, complete = constrained_generate(
        model.logits, prefix, grammar, vocab, max_tokens=32
    )

    by_name = {fn.name: fn for fn in functions}
    if complete and text in by_name:
        return by_name[text]

    msg = f"⚠ Function selection fell back for prompt: {request!r}"
    print(msg, file=sys.stderr)
    return functions[0]


def generate_arguments(
    model: LLM,
    vocab: Vocab,
    fn: FunctionDef,
    request: str,
) -> Dict[str, Any]:
    """Generate function arguments using constrained decoding."""
    _, _, build_object_matcher = _import_grammar()

    schema = [(name, spec.type) for name, spec in fn.parameters.items()]
    grammar = build_object_matcher(schema)
    prefix = model.encode(arguments_prompt(fn, request))
    text, complete = constrained_generate(
        model.logits, prefix, grammar, vocab, max_tokens=128
    )

    if not complete:
        msg = f"⚠ Argument generation incomplete for {fn.name}: {request!r}"
        print(msg, file=sys.stderr)

    try:
        raw = json.loads(text) if text else {}
    except json.JSONDecodeError:
        msg = f"⚠ Argument JSON unparsable for {fn.name}: {text!r}"
        print(msg, file=sys.stderr)
        return {}

    result: Dict[str, Any] = {}
    for name, spec in fn.parameters.items():
        if name in raw:
            try:
                if spec.type == "number":
                    result[name] = float(raw[name])
                elif spec.type == "integer":
                    result[name] = int(raw[name])
                elif spec.type == "boolean":
                    result[name] = bool(raw[name])
                else:
                    result[name] = str(raw[name])
            except (TypeError, ValueError):
                result[name] = raw[name]
    return result


def run(
    model: LLM,
    vocab: Vocab,
    functions: List[FunctionDef],
    prompts: List[PromptItem],
) -> List[CallResult]:
    """Process all prompts."""
    results: List[CallResult] = []
    for idx, item in enumerate(prompts):
        print(f"[INFO] processing prompt {idx + 1}/{len(prompts)}")
        fn = select_function(model, vocab, functions, item.prompt)
        params = generate_arguments(model, vocab, fn, item.prompt)
        res = CallResult(
            prompt=item.prompt, name=fn.name, parameters=params
        )
        results.append(res)
    return results
