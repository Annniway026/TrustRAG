"""Deterministic fixture backend for smoke tests with no model or API keys."""

DIRECT = "What is the capital of France?"
SINGLE = "Which element has the chemical symbol Ag?"
MULTI = "In which country was Marie Curie born?"
MISSING = "What is the capital of the fictional planet Zorlan?"
QUESTIONS = (
    {"id": "france", "question": DIRECT, "answers": ["Paris"]},
    {"id": "silver", "question": SINGLE, "answers": ["silver"]},
    {"id": "curie", "question": MULTI, "answers": ["Poland"]},
    {"id": "unknown", "question": MISSING, "answers": ["Zorlan City"]},
)
PASSAGES = (
    {"id": "paris", "title": "France", "text": "Paris is the capital of France."},
    {"id": "ag", "title": "Silver", "text": "Silver has the chemical symbol Ag."},
    {"id": "birth", "title": "Marie Curie", "text": "Marie Curie was born in Warsaw."},
    {"id": "warsaw", "title": "Warsaw", "text": "Warsaw is a city in Poland."},
)


class DemoModel:
    def route(self, question):
        return {DIRECT: "direct", SINGLE: "single", MULTI: "multi", MISSING: "single"}[question]

    def answer(self, question, evidence):
        if question == DIRECT:
            return "Lyon" if evidence is None else "Paris" if evidence else None
        if question == SINGLE:
            return "silver" if evidence else None
        if question == MULTI:
            return "Poland" if evidence and any("city in Poland" in item for item in evidence) else None
        return None

    def claims(self, question, answer, evidence=None):
        template = {
            DIRECT: "{} is the capital of France.",
            SINGLE: "{} has the chemical symbol Ag.",
            MULTI: "Marie Curie was born in {}.",
        }[question]
        return [template.format(answer)]

    def followup(self, question, evidence, previous_queries):
        return "Warsaw city Poland" if question == MULTI else None

    def repair_query(self, question, answer, unsupported, evidence, previous_queries):
        return {DIRECT: "Paris France capital", MULTI: "Warsaw city Poland"}.get(question)

    def revise(self, question, answer, unsupported, evidence):
        return self.answer(question, evidence)


class DemoVerifier:
    def scores(self, claims, evidence):
        document = " ".join(evidence).casefold()
        scores = []
        for claim in claims:
            claim = claim.casefold()
            joint_support = (
                claim == "marie curie was born in poland."
                and "marie curie was born in warsaw." in document
                and "warsaw is a city in poland." in document
            )
            scores.append(1.0 if claim in document or joint_support else 0.0)
        return scores
