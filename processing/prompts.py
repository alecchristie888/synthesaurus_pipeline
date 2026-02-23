from papers import Paper
from typing import List, Tuple
import json

KEYWORD_ABSTRACT_LENGTH = 512

def synthetic_bootstrap_examples_prompt(criteria, schema, already_generated_titles):
    already_generated_instruction = "" if not len(already_generated_titles) > 0 else f". Some already generated titles are given, please ensure that your titles are varied and not too similar to the examples provided"
    already_generated_titles_prompt_str = "\nAlready generated titles:\n"
    for title in already_generated_titles:
        already_generated_titles_prompt_str += f"\"{title}\"\n"
    already_generated_titles_prompt_str += "\n"

    prompt = f"""You are an expert in generating synthetic data and evidence synthesis of academic literature. Given the inclusion criteria below, generate ten varied academic paper titles and abstracts that would meet the inclusion criteria. Write these in an academic tone and do not mention the inclusion criteria or review process in the text. The titles and abstracts should be varied and not too similar to each other. Use a mix of both very coarse and fine-grained terminology. Also consider that uncertain titles and abstracts where the full text meets the criteria may also be included, so these should feature too{already_generated_instruction}:

Criteria: "{criteria}"

Use only plain text in the title and abstract, no markdown or other formatting. The json schema is as follows:
{json.dumps(schema, indent=2)}
{already_generated_titles_prompt_str}

Result: """
    return prompt

def keyword_meta_prompt(criteria, example_papers : List[Paper] =[]):
    examples_str = ""
    examples_instructions = ""
    if len(example_papers) > 0:
        examples_instructions = ", already included paper titles and abstracts"
        examples_str = "\nIncluded titles and abstracts:\n"
        for example in example_papers:
            trimmed_abstract = example.abstract[:KEYWORD_ABSTRACT_LENGTH] + "..." if len(example.abstract) > KEYWORD_ABSTRACT_LENGTH else example.abstract
            trimmed_abstract = trimmed_abstract.strip()
            examples_str += f"Title: {example.title}\nAbstract: {trimmed_abstract}\n\n"

    meta_prompt = f"""Your task is to take the following literature review criteria{examples_instructions} and suggest a list of keywords that could be used for a broad search for papers that might be relevant to this review inclusion criteria:
\"\"\"{criteria}\"\"\"

Please provide a list of five to twenty keywords that could be used to search for papers that could find papers that meet the inclusion criteria. The keywords should be relevant to the criteria and should be broad enough to capture a wide range of papers that might be relevant to the criteria.
{examples_str}
Remember to respond in json format. For example:
{{"keywords": ["keyword1", "keyword2 phrase", "keyword3 phrase"]}}
"""
    return meta_prompt

def criteria_meta_prompt_few_shot_reasoning(criteria, title, abstract, example_papers : List[Tuple[Paper,dict]] = []):
    messages = [{"role": "user", "content": f"""You are an expert in evidence synthesis and have been asked to review a paper to determine if it meets the following inclusion criteria:
"{criteria}"
Please read the title and abstract of the paper and decide if it meets the inclusion criteria. If it does, respond with the following json:
{{"reasoning": "Step by step thoughts for each test in the criteria. Concise reasoning for inclusion.", "data": {{"include": true}}}}
If it does not, respond with the following json:
{{"reasoning": "Step by step thoughts for each test in the criteria. Concise reasoning for exclusion.", "data": {{"include": false}}}}

"""}]

    first = True
    if len(example_papers) > 0:
        for example, resp_obj in example_papers:
            new_msg = {"role": "user", "content": ""}
            if first:
                new_msg = messages[0]
            else:
                messages.append(new_msg)

            first = False

            new_msg["content"] += f"Title: {example.title}\nAbstract: {example.abstract}\nResult: "
            messages.append({"role": "assistant", "content": json.dumps(resp_obj)})

    msg = messages[0]

    if len(example_papers) > 0:
        messages.append({"role": "user", "content": ""})
        msg = messages[-1]

    msg["content"] += f"Title: {title}\nAbstract: {abstract}\nResult: "

    return messages

def criteria_meta_prompt_few_shot_include_only(criteria, title, abstract, example_papers : List[Tuple[Paper,dict]] = []):
    prompt = f"""You are an expert in evidence synthesis and have been asked to review a paper to determine if it meets the following inclusion criteria:
"{criteria}"
Please read the title and abstract of the paper and decide if it meets the inclusion criteria. If it does, respond with the following json:
{{"reasoning": "Step by step thoughts for each test in the criteria. Concise reasoning for inclusion.", "data": {{"include": true}}}}
If it does not, respond with the following json:
{{"reasoning": "Step by step thoughts for each test in the criteria. Concise reasoning for exclusion.", "data": {{"include": false}}}}
"""

    if len(example_papers) > 0:
            prompt += "\nBelow are the titles and abstracts of papers that have already been reviewed and whether or not they were included:\n"
            for example, resp_obj in example_papers:
                prompt += f"\nTitle: {example.title}\nAbstract: {example.abstract}\nIncluded: {resp_obj['data']['include']}\n"

    prompt += f"\nNow review the following paper, remember to response in json format with the reasoning for your decision.\n"
    prompt += f"Title: {title}\nAbstract: {abstract}\n"
    prompt += f"Result: "

    messages = [{"role": "user", "content": prompt}]

    return messages

