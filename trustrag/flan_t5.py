"""Native FLAN-T5 inference with text prompts, independent of a chat server."""

import re
from importlib.metadata import version
from .adaptive import demonstrations

from .models import ATTRIBUTE_CLAIMS_INSTRUCTION, CLAIM_CONVERSION_VERSION, ModelError, convert_claims, validate_claims


def optional_text(text):
    text = text.strip()
    if not text:
        raise ModelError("FLAN-T5 returned empty text.")
    return None if text.casefold().rstrip(".!") in {"unanswerable", "unknown", "none"} else text


CLAIM_TAG = re.compile(r"(?:^|(?<=\s))(main|condition)\s*:", re.IGNORECASE)

# The T5 vocabulary has no newline token: newlines in the prompt are read as spaces and
# the decoder cannot emit them, so claims are delimited by inline "main:"/"condition:" tags.
# Few-shot examples are deliberately disjoint from tests/fixtures/claim_conversion.json.
CLAIM_INSTRUCTION = (
    "Rewrite the proposed answer as self-contained factual claims. "
    "Start each claim with a tag. main: states that the answer satisfies what the question asks, "
    "one claim per answer item. condition: restates another descriptive detail the question gives. "
    "Keep negation, numbers, comparisons and uncertainty. "
    "Do not add facts or names that are not in the question or answer.\n\n"
    "Question: Which physicist born in Ulm developed the theory of relativity?\n"
    "Proposed answer: Albert Einstein\n"
    "Claims: main: Albert Einstein developed the theory of relativity. "
    "condition: Albert Einstein was born in Ulm.\n\n"
    "Question: In which city was the composer of the opera Carmen born?\n"
    "Proposed answer: Paris\n"
    "Claims: main: The composer of the opera Carmen was born in Paris.\n\n"
    "Question: Which river is longer, the Thames or the Severn?\n"
    "Proposed answer: the Severn\n"
    "Claims: main: The Severn is longer than the Thames.\n\n"
    "Question: Was the old bridge, which crosses the canal, completed before 1900?\n"
    "Proposed answer: no\n"
    "Claims: main: The old bridge was not completed before 1900. "
    "condition: The old bridge crosses the canal.\n\n"
    "Question: Which two ingredients does the bakery's oldest recipe use?\n"
    "Proposed answer: rye flour and honey\n"
    "Claims: main: The bakery's oldest recipe uses rye flour. "
    "main: The bakery's oldest recipe uses honey."
)


def parse_claims(text):
    """Parse tagged claims; untagged output (older prompts) is split by line and gated as main."""
    parts = CLAIM_TAG.split(text)
    if len(parts) == 1:
        claims = [re.sub(r"^(?:[-*]|\d+[.)])\s*", "", line.strip()).strip()
                  for line in text.splitlines() if line.strip()]
        return validate_claims(claims)
    if parts[0].strip():
        raise ModelError(f"FLAN-T5 claims contain untagged text: {parts[0].strip()[:120]!r}")
    return validate_claims([{"claim": claim, "role": role.casefold()}
                            for role, claim in zip(parts[1::2], parts[2::2], strict=True)])


# Comparison / yes-no questions: one claim per compared entity, delimited by inline "main:" tags because
# T5 cannot emit newlines. The example is disjoint from the CLAIM_INSTRUCTION examples and test fixtures.
ATTRIBUTE_INSTRUCTION = (
    ATTRIBUTE_CLAIMS_INSTRUCTION + " Start each claim with main:.\n\n"
    "Question: Which film came out first, Alpha Road or Beta Street?\n"
    "Entities: Alpha Road; Beta Street\n"
    "Evidence: Alpha Road is a 1971 drama film. Beta Street is a 1980 comedy film.\n"
    "Claims: main: Alpha Road was released in 1971. main: Beta Street was released in 1980."
)


def parse_attribute_claims(text):
    """Candidate attribute claims from tagged output; untagged output is one candidate, leading text is dropped."""
    parts = CLAIM_TAG.split(text)
    return [text.strip()] if len(parts) == 1 else [claim.strip() for claim in parts[2::2]]


class FlanT5Model:
    def __init__(self, model_name, revision, cache_dir, max_tokens, max_input_tokens,
                 device="auto", dtype="auto", dataset=None):
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as error:
            raise ModelError("Install requirements-model.txt before running FLAN-T5.") from error
        self.torch = torch
        # Selects the official Adaptive-RAG few-shot prompts for QA and IRCoT reasoning.
        self.adaptive_dataset = dataset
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
            "decoding": "greedy", "prompt_version": "flan-text-v1",
            "claim_conversion_version": CLAIM_CONVERSION_VERSION,
            "role_output_limits": {"answer": 200, "reasoning": 200, "claims": 160, "query": 64, "revise": 64},
            "torch": version("torch"), "transformers": version("transformers"),
        }

    def generate(self, instruction, fields, label, output_limit, require_complete=False):
        prompt = instruction + "\n\n" + "\n\n".join(f"{key}:\n{value}" for key, value in fields) + f"\n\n{label}:"
        return self.generate_prompt(prompt, output_limit, require_complete)

    def generate_prompt(self, prompt, output_limit, require_complete=False, allow_empty=False):
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=False)
        count = inputs["input_ids"].shape[1]
        if count > self.max_input_tokens:
            # Keep generator and verifier evidence consistent: do not silently
            # discard evidence here while the verifier still sees all passages.
            raise ModelError(f"FLAN-T5 input has {count} tokens, exceeding {self.max_input_tokens}; lower context-chars or increase max-input-tokens.")
        inputs = {key: tensor.to(self.device) for key, tensor in inputs.items()}
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, do_sample=False, num_beams=1,
                                            max_new_tokens=min(self.max_tokens, output_limit))
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        if require_complete and generated[0][-1].item() != self.tokenizer.eos_token_id:
            raise ModelError("FLAN-T5 claim conversion reached its output limit; claims may be incomplete.")
        text = self.tokenizer.decode(generated[0], skip_special_tokens=True).strip()
        if not text and not allow_empty:
            raise ModelError("FLAN-T5 returned empty text.")
        return text

    def answer(self, question, evidence):
        # nor_qa uses the no-context prompt; oner_qa and the IRCoT final reader use the context prompt.
        return optional_text(self.qa_generate(question, evidence, [], "direct" if evidence is None else "answer"))

    def qa_generate(self, question, evidence, sentences, kind):
        if not self.adaptive_dataset:
            raise ModelError("FLAN-T5 needs a dataset to select the official Adaptive-RAG prompts.")
        prefix = "Answer the following question" + (" by reasoning step-by-step." if kind == "cot" else ".")
        context = "\n\n".join(evidence or [])
        test = (context + "\n\n" if context else "") + f"Q: {prefix}\n{question}\nA: " + " ".join(sentences)
        examples = demonstrations(self.adaptive_dataset, kind)
        # Upstream removes whole demonstrations from the front to fit the model budget.
        while examples and len(self.tokenizer.encode("\n\n\n".join(examples + [test]))) + 200 > self.max_input_tokens:
            examples.pop(0)
        return self.generate_prompt("\n\n\n".join(examples + [test]), 200, allow_empty=kind == "cot")

    def reason(self, question, evidence, sentences):
        text = self.qa_generate(question, evidence, sentences, "cot")
        # The official implementation keeps only the first spaCy sentence.
        try:
            import spacy
            if not hasattr(self, "sentence_splitter"):
                self.sentence_splitter = spacy.load("en_core_web_sm")
            return next(iter(self.sentence_splitter(text).sents)).text.strip()
        except (ImportError, OSError) as error:
            raise ModelError("IRCoT needs spaCy en_core_web_sm; install requirements-model.txt and run python -m spacy download en_core_web_sm.") from error
        except StopIteration:
            return None

    def claims(self, question, answer, evidence=None):
        def tagged():
            return parse_claims(self.generate(
                CLAIM_INSTRUCTION, [("Question", question), ("Proposed answer", answer)], "Claims", 160,
                require_complete=True))

        def attributes(entities, passages):
            # A truncated, empty or over-long generation yields no attribute claim: fall back to tagged().
            try:
                return parse_attribute_claims(self.generate(
                    ATTRIBUTE_INSTRUCTION, [("Question", question), ("Entities", "; ".join(entities)),
                                            ("Evidence", "\n\n".join(passages))], "Claims", 160,
                    require_complete=True))
            except ModelError:
                return []

        return convert_claims(question, answer, evidence, tagged, attributes)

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
