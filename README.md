*This project has been created as part of the 42 curriculum by ayamhija.*

# call me maybe — Function Calling via Constrained Decoding

## Description

**call me maybe** turns natural-language requests into structured, typed
function calls. Given a prompt such as *"What is the sum of 40 and 2?"* it does
**not** answer `42`; instead it produces the call the program should make:

```json
{ "prompt": "What is the sum of 40 and 2?", "name": "fn_add_numbers", "parameters": { "a": 40.0, "b": 2.0 } }
```

The hard guarantee of this project is **100% valid, schema-compliant JSON**,
even though the underlying model (Qwen3-0.6B, ~0.5B parameters) is far too small
to reliably produce structured output on its own. We achieve this with
**constrained decoding**: at every generation step we mask out every token that
would break the JSON structure or the parameter schema, so the model can only
ever choose among valid continuations.

## Instructions

Requirements: Python 3.10+, [`uv`](https://docs.astral.sh/uv/). On NixOS a
ready-made dev shell is provided:

```sh
nix develop          # python311 + uv + make + the needed runtime libs
```

Install dependencies (the reviewer / moulinette only needs this step):

```sh
uv sync
```

Run on the default files (`data/input/` → `data/output/`):

```sh
uv run python -m src
```

Or via the Makefile:

```sh
make install   # uv sync
make run       # uv run python -m src
make lint      # flake8 + mypy (project flags)
make test      # pytest (grammar + decoder + pipeline, no model needed)
make clean     # remove caches
```

## Example usage

```sh
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

Each object in the output array contains exactly `prompt`, `name` and
`parameters`.

## Running with the real model

`uv sync` installs the dependencies, including the provided `llm_sdk`, which
pulls in `torch`, `transformers` and `huggingface-hub`. The model itself is
**not** vendored — it is downloaded automatically from the Hugging Face Hub the
**first time** you run the program.

```sh
uv sync                       # installs deps (torch is large; first sync is slow)
uv run python -m src          # FIRST run downloads Qwen/Qwen3-0.6B (~1.2 GB) to the HF cache
```

What to expect:

- **First run**: downloads the model + tokenizer + `vocab.json` into the
  Hugging Face cache (`~/.cache/huggingface/`, or `$HF_HOME` if set). Needs
  network access. Subsequent runs reuse the cache and start fast.
- **No GPU required**: on CPU the SDK runs in `float32`. A GPU (CUDA) or Apple
  `mps` is used automatically if available.
- **Output**: `data/output/function_calling_results.json` is created. The
  directory is generated on demand and is git-ignored.

### Manual test with the real model

```sh
# 1. make sure the input files are present
ls data/input/functions_definition.json data/input/function_calling_tests.json

# 2. run end to end (downloads the model on first invocation)
uv run python -m src

# 3. inspect the result
cat data/output/function_calling_results.json
```

Verify that each entry's `name` is one of the defined functions and that the
`parameters` keys and types match `functions_definition.json`. Because of
constrained decoding the file is always valid JSON, so `python -m json.tool
data/output/function_calling_results.json` should always succeed.

### Choosing / changing the model

```sh
uv run python -m src --model Qwen/Qwen3-0.6B    # default
```

Any compatible causal-LM identifier works as long as the project still runs
with `Qwen/Qwen3-0.6B`.

### Offline / pre-downloading

To pre-fetch the model (e.g. before an evaluation with no network), trigger one
run while online, or warm the cache explicitly:

```sh
uv run python -c "from llm_sdk import Small_LLM_Model; Small_LLM_Model('Qwen/Qwen3-0.6B')"
```

After it is cached you can run fully offline with `HF_HUB_OFFLINE=1`.

> Note: the `make test` target uses a scripted fake model and needs **no
> download** — it validates the grammar, decoder and pipeline logic. The steps
> above are how you exercise the **real** Qwen3-0.6B model.

## Algorithm explanation (constrained decoding)

Generation is greedy and token-by-token. The whole approach rests on one
operation: **before** the model picks a token, we restrict the choice to tokens
that keep the output valid.

1. **Grammar as an incremental matcher.** A grammar is an *immutable* state
   machine that consumes one character at a time (`src/grammar/`). Feeding it a
   character returns the next state or `None` (the character is illegal here).
   - `LiteralMatcher` — exact structural text (`{`, `"a":`, `,`, `}`).
   - `NumberMatcher` / `IntegerMatcher` — `-?digits(.digits)?`.
   - `StringMatcher` — a quoted string with escape handling.
   - `BoolMatcher` — `true` / `false`.
   - `ConcatMatcher` — glues the above into a full object whose **keys are
     fixed** (from the schema, in order) and whose **values are model-chosen**.
   - `ChoiceMatcher` — a trie that accepts exactly one of the known function
     names (used for function selection).

2. **Token masking.** Token strings are multi-character (byte-level BPE). At
   each step the decoder (`src/decoder.py`):
   - asks the grammar which *first characters* are currently legal (a quick
     probe over printable ASCII);
   - for each legal first character, takes the vocabulary tokens that start with
     it (via a precomputed first-character index) and replays the token's full
     text through the grammar;
   - keeps only the tokens that survive — every other token is effectively set
     to `-∞`;
   - picks the highest-logit survivor (`argmax`), appends it, and advances the
     grammar.

3. **Two stages.**
   - *Selection* — constrain output to the set of function names; the model
     chooses one. The function is therefore chosen **by the LLM**, not by
     heuristics.
   - *Arguments* — build the object grammar from the chosen function's schema
     and decode the argument JSON.

Because invalid tokens are impossible to emit, the produced string always parses
and always matches the schema.

## Design decisions

- **Immutable character-level matchers.** Simple to reason about and to test in
  isolation, and they compose (`ConcatMatcher`) without special-casing.
- **First-character index over the vocabulary** (`src/vocab.py`). Naively
  testing all ~151k tokens every step is wasteful; indexing by first character
  means we only validate the handful that could possibly fit.
- **Byte-level token decoding.** Qwen's `vocab.json` stores byte-level-encoded
  token strings; we reverse the GPT-2 byte↔unicode map to recover real text,
  which is what the grammar matches against.
- **Canonical, whitespace-free intermediate JSON.** Structural characters are
  forced, so the decoder is deterministic; the final file is then re-serialised
  with `json.dump` for readability.
- **pydantic everywhere** (`src/schema.py`) so malformed input files are
  rejected with precise messages, and the output shape is guaranteed.
- **Graceful degradation.** Bad input → clear error and non-zero exit; a failed
  selection falls back to the first function; unparsable arguments yield `{}`.
  The program never crashes with a traceback.

## Performance analysis

- **Validity:** 100% by construction — invalid tokens cannot be selected.
- **Accuracy:** depends on the model's argmax among *valid* tokens. Selection is
  a short constrained choice and argument values are short, which plays to the
  small model's strengths; the example set resolves correctly.
- **Speed:** the dominant cost is one model forward pass per generated token
  (the SDK exposes no KV-cache, so each step recomputes the sequence). Outputs
  are short (a small JSON object), so the example set completes well within the
  5-minute budget. The first run also downloads the model (~1.2 GB) from the
  Hugging Face Hub.
- **Possible optimisations** (see Bonus ideas): cache the allowed-token set per
  grammar state, batch prompts, and reuse encodings.

## Challenges faced

- **Multi-character tokens vs. a character grammar.** Solved by replaying a
  token's full decoded text through the grammar and accepting it only if every
  character is legal.
- **Byte-level vocabulary.** Token strings aren't plain text; recovering the
  real characters required reversing the GPT-2 byte map.
- **Whitespace.** Spaces are illegal in structural positions but legal inside
  strings; the matchers enforce exactly that, so values may contain spaces while
  the structure stays canonical.
- **Stopping cleanly.** The grammar signals completion (`is_complete`) so we
  stop exactly at the closing brace instead of relying on an end-of-text token.

## Testing strategy

Tests live in `tests/` and need **no model** — a character-level `FakeLLM`
scripts exact outputs so the decoder and pipeline are tested deterministically:

- `test_grammar.py` — each matcher accepts valid values and rejects invalid
  ones (floats, ints, strings with escapes, booleans, full objects, choices).
- `test_decoder.py` — the masking loop produces the scripted string and, when
  the model "wants" an illegal trailing character, the mask forces a clean stop.
- `test_pipeline.py` — end-to-end selection + argument extraction.

Run them with `make test`.

## Resources

- Hugging Face — *tokenizers* and byte-level BPE documentation.
- GPT-2 `bytes_to_unicode` mapping (byte-level encoding reference).
- JSON specification (RFC 8259) — number and string grammars.
- Background reading on constrained / structured decoding and grammar-based
  sampling.
- Qwen3 model card (`Qwen/Qwen3-0.6B`).

### Use of AI

AI assistance was used to: draft and review the grammar/decoder design,
sanity-check the byte-level decoding approach, and accelerate boilerplate
(docstrings, argument parsing, README scaffolding). Every generated piece was
read, understood, tested, and adapted by hand — the constrained-decoding logic
and its tests were verified against concrete inputs.
