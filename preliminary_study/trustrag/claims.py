FEW_SHOT = """Rewrite the question and answer as one complete statement.

Question: Who wrote Hamlet?
Answer: William Shakespeare
Statement: William Shakespeare wrote Hamlet.

Question: Were Tokyo and Osaka founded in the same country?
Answer: yes
Statement: Tokyo and Osaka were founded in the same country.

Question: When was the Eiffel Tower completed?
Answer: 1889
Statement: The Eiffel Tower was completed in 1889.

"""


def extract_claim(gen, question, answer):
    """Turn (question, short answer) into one self-contained statement the verifier can check.
    Short-answer QA has one claim per answer, so no further splitting is needed."""
    s = gen.run(FEW_SHOT + f"Question: {question}\nAnswer: {answer}\nStatement:", 512, 64)
    if len(s.split()) < 3:                                   # fallback if the model fails
        s = f'The answer to "{question}" is {answer}.'
    return s
