from . import json_schema_to_grammar

def dict_from_row(row):
    return dict(zip(row.keys(), row))

# extracts probability of yes from a response from an OpenAI API call
def response_yes_prob(response):
    probs = response.completion_probabilities[0]["probs"]
    case_tokens = {}
    for token_prob in probs:
        lcase_token = token_prob["tok_str"].lower().strip()
        prob = token_prob["prob"]
        if lcase_token in case_tokens:
            case_tokens[lcase_token] += prob
        else:
            case_tokens[lcase_token] = prob
    return case_tokens.get("yes", 0)

# Stats is a class that holds the number of tokens processed and generated
class Stats:
    def __init__(self):
        self.tokens_processed = 0
        self.tokens_generated = 0

    def combine(self, other):
        self.tokens_processed += other.tokens_processed
        self.tokens_generated += other.tokens_generated

    def __str__(self):
        return f"processed: {self.tokens_processed}, generated: {self.tokens_generated}"

    def __repr__(self):
        return str(self)