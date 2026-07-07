"""Entry point for the function calling system."""

import sys
import os
import argparse
from dataclasses import dataclass
from .models import load_functions, load_prompts, save_results
from .pipeline import LLM, Vocab, run


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class Config:
    """Command-line configuration."""
    functions_definition: str = "data/input/functions_definition.json"
    input: str = "data/input/function_calling_tests.json"
    output: str = "data/output/function_calling_results.json"
    model: str = "Qwen/Qwen3-0.6B"


def _validate_path(path: str, is_output: bool = False) -> None:
    """Validate file path for safety and format."""
    # Check JSON extension
    if not path.endswith(".json"):
        raise ValueError(f"File must be a JSON file: {path}")

    # Check output directory constraint - must be in data/output
    if is_output:
        if "data/output" not in path:
            msg = f"Output file must be in a data/output directory: {path}"
            raise ValueError(msg)
    else:
        # Check if input files exist
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Input file not found: {path}")


# ============================================================================
# MAIN
# ============================================================================

def parse_args() -> Config:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--functions_definition", default=Config.functions_definition
    )
    parser.add_argument("--input", default=Config.input)
    parser.add_argument("--output", default=Config.output)
    parser.add_argument("--model", default=Config.model)
    args = parser.parse_args()

    # Validate paths
    _validate_path(args.functions_definition, is_output=False)
    _validate_path(args.input, is_output=False)
    _validate_path(args.output, is_output=True)

    return Config(
        functions_definition=args.functions_definition,
        input=args.input,
        output=args.output,
        model=args.model,
    )


def main() -> int:
    """Main entry point."""
    try:
        config = parse_args()
        print(f"Loading functions from {config.functions_definition}")
        functions = load_functions(config.functions_definition)
        print(f"Loaded {len(functions)} functions")

        print(f"Loading prompts from {config.input}")
        prompts = load_prompts(config.input)
        print(f"Loaded {len(prompts)} prompts")

        if not prompts:
            save_results(config.output, [])
            return 0

        print(f"Initializing model: {config.model}")
        model = LLM(config.model)
        vocab = Vocab.from_file(model.vocab_path())

        print("Running pipeline...")
        results = run(model, vocab, functions, prompts)

        print(f"Saving {len(results)} results to {config.output}")
        save_results(config.output, results)

        print(f"✓ Generated {len(results)} results")
        return 0

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
