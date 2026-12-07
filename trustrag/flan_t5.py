"""Native FLAN-T5 inference with text prompts, independent of a chat server."""

import re
from importlib.metadata import version

from .models import (ATTRIBUTE_CLAIMS_INSTRUCTION, ATTRIBUTE_EXAMPLES, FACTOID_CLAIM_INSTRUCTION, ModelError, ROUTES,
                     claim_lines, convert_claims)


def optional_text(text):
    text = text.strip()
    if not text:
        raise ModelError("FLAN-T5 returned empty text.")
    return None if text.casefold().rstrip(".!") in {"unanswerable", "unknown", "none"} else text


def parse_route(text):
    route = text.strip().casefold().rstrip(".! ")
    if route not in ROUTES:
        raise ModelError(f"FLAN-T5 returned an invalid route: {text[:120]!r}")
    return route


def parse_claims(text):
    claims = [re.sub(r"^(?:[-*]|\d+[.)])\s*", "", line.strip()).strip()
              for line in text.splitlines() if line.strip()]
    if not claims or any(optional_text(claim) is None for claim in claims):
        raise ModelError("FLAN-T5 did not produce factual claims.")
    return list(dict.fromkeys(claims))


def choice_prefixes(sequences):
    allowed = {}
    for sequence in sequences:
        for offset, token in enumerate(sequence):
            allowed.setdefault(tuple(sequence[:offset]), set()).add(token)
    return {prefix: sorted(tokens) for prefix, tokens in allowed.items()}


class FlanT5Model:
    def __init__(self, model_name, revision, cache_dir, max_tokens, max_input_tokens,
                 device="auto", dtype="auto"):
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as error:
            raise ModelError("Install requirements-model.txt before running FLAN-T5.") from error
        self.torch = torch
        self.max_tokens = max_tokens
        self.max_input_tokens = max_input_tokens
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ModelError("CUDA was requested but is unavailable.")
        if dtype == "auto":
            dtype = "bfloat16" if self.device == "cuda" and torch.cuda.is_bf16_supported() else "float32"
        if dtype == "bfloat16" and self.device == "cuda" and not torch.cuda.is_bf16_supported():
            raise ModelError("The selected GPU does not support bfloat16; use float32.")
        self.dtype = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, cache_dir=str(cache_dir))
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, revision=revision, cache_dir=str(cache_dir),
            torch_dtype=getattr(torch, dtype), device_map={"": self.device}, low_cpu_mem_usage=True,
        )
        if self.model.config.model_type != "t5":
            raise ModelError("The flan-t5 backend requires a T5 encoder-decoder checkpoint.")
        self.model.eval()
        self.metadata = {
            "model_version": getattr(self.model.config, "_commit_hash", None) or revision,
            "device": self.device, "dtype": self.dtype, "max_input_tokens": max_input_tokens,
            "decoding": "greedy", "prompt_version": "flan-text-v3.1",
            "router_decoding": "constrained-direct-single-multi",
            "role_output_limits": {"route": 8, "answer": 64, "factoid_claim": 64, "attribute_claims": 160,
                                   "query": 64, "revise": 64},
            "torch": version("torch"), "transformers": version("transformers"),
        }

    def generate(self, instruction, fields, label, output_limit, choices=None):
        prompt = instruction + "\n\n" + "\n\n".join(f"{key}:\n{value}" for key, value in fields) + f"\n\n{label}:"
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=False)
        count = inputs["input_ids"].shape[1]
        if count > self.max_input_tokens:
            # Keep generator and verifier evidence consistent: do not silently
            # discard evidence here while the verifier still sees all passages.
            raise ModelError(f"FLAN-T5 input has {count} tokens, exceeding {self.max_input_tokens}; lower context-chars or increase max-input-tokens.")
        inputs = {key: tensor.to(self.device) for key, tensor in inputs.items()}
        options = {}
        if choices:
            sequences = [self.tokenizer.encode(choice, add_special_tokens=True) for choice in choices]
            allowed = choice_prefixes(sequences)
            def allowed_tokens(batch_id, prefix):
                # T5 starts the decoder with one pad token; it is not part of the label.
                return allowed.get(tuple(prefix.tolist()[1:]), [self.tokenizer.eos_token_id])
            options["prefix_allowed_tokens_fn"] = allowed_tokens
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, do_sample=False, num_beams=1,
                                            max_new_tokens=min(self.max_tokens, output_limit), **options)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        text = self.tokenizer.decode(generated[0], skip_special_tokens=True).strip()
        if not text:
            raise ModelError("FLAN-T5 returned empty text.")
        return text

    def route(self, question):
        return parse_route(self.generate(
            "Choose a question answering strategy. Reply direct for stable common knowledge; "
            "single for a fact found in one passage; multi for connecting facts across passages. "
            "Output exactly one word: direct, single, or multi.",
            [("Question", question)], "Strategy", 8, choices=ROUTES))

    def answer(self, question, evidence):
        instruction = "Answer the question with a short answer. If the answer cannot be determined, output unanswerable."
        fields = [("Question", question)]
        if evidence is not None:
            instruction += " Use only the evidence below."
            fields.append(("Evidence", "\n\n".join(evidence)))
        return optional_text(self.generate(instruction, fields, "Answer", 64))

    def claims(self, question, answer, evidence=None):
        # One generation for factoid questions; for comparison / yes-no questions one attribute generation,
        # plus a factoid generation if every attribute claim is dropped. The trace counts one claim_conversion.
        def factoid():
            return parse_claims(self.generate(FACTOID_CLAIM_INSTRUCTION + " Output only that sentence.",
                                              [("Question", question), ("Answer", answer)], "Sentence", 64))[0]

        def attributes(entities, passages):
            text = self.generate(
                ATTRIBUTE_CLAIMS_INSTRUCTION + " Output one sentence per line, without explanations.\n\n"
                + ATTRIBUTE_EXAMPLES,
                [("Question", question), ("Entities", "; ".join(entities)), ("Evidence", "\n\n".join(passages))],
                "Statements", 160)
            lines = claim_lines(text)
            return parse_claims("\n".join(lines)) if lines else []

        return convert_claims(question, answer, evidence, factoid, attributes)

    def followup(self, question, evidence, previous_queries):
        return optional_text(self.generate(
            "Write one short search query for the next missing fact needed to answer the question. "
            "Use named entities in the evidence. Avoid previous queries. If the evidence is sufficient, output none.",
            [("Question", question), ("Previous queries", "\n".join(previous_queries)),
             ("Evidence", "\n\n".join(evidence))], "Search query", 64))

    def repair_query(self, question, answer, unsupported, evidence, previous_queries):
        return optional_text(self.generate(
            "Write one new short search query to resolve unsupported claims and answer the question. "
            "The draft and claims may be wrong. Avoid previous queries. If no useful query exists, output none.",
            [("Question", question), ("Draft", answer or "unanswerable"),
             ("Unsupported claims", "\n".join(unsupported)), ("Previous queries", "\n".join(previous_queries)),
             ("Evidence", "\n\n".join(evidence))], "Search query", 64))

    def revise(self, question, answer, unsupported, evidence):
        return optional_text(self.generate(
            "Correct the draft using only the evidence. Answer the question with a short answer. "
            "Remove unsupported details. If the evidence is insufficient, output unanswerable.",
            [("Question", question), ("Draft", answer or "unanswerable"),
             ("Unsupported claims", "\n".join(unsupported)),
             ("Evidence", "\n\n".join(evidence))], "Corrected answer", 64))
