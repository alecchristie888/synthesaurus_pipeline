import papers
import logging
import json
import llms
from concurrent.futures import ThreadPoolExecutor, as_completed

MAX_CONCURRENCY = 10

def zero_shot_test(paper_row, node, stats, debug_obj, examples=[]):
    # chunk the paper
    paper = papers.get_paper_details_xml(paper_row['xml_content'])
    chunks = papers.get_paper_chunks(paper_row['xml_content'])

    extract_long_prompt = node['extract_long_description']
    extract_short_prompt = node['extract_short_description']
    extract_schema = json.loads(node['extract_schema'])
    extract_short_schema = None
    number_of_answers = node['number_of_answers']

    if node['extract_short_schema'] is not None and node['extract_short_schema'] != "":
        extract_short_schema = json.loads(node['extract_short_schema'])

    extract_prompt_schema = extract_short_schema if extract_short_schema else extract_schema

    all_sentences = [sent for chunk in chunks for sent in chunk['sentences']]

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENCY) as executor:
        def process_window(sentences):
            numbered_sentences = list(zip(range(1, len(sentences)+1), sentences))
            number_to_sentence = {num: sent for num, sent in numbered_sentences}
            sentences_str = "\n\n".join([f"#{num}: '{' '.join(sent)}'" for num, sent in numbered_sentences])
            schema = {
                "type": "object",
                "properties": {
                    "relevant_paragraphs": {
                        "type": "array",
                        "items": {
                            "type": "integer"
                        }
                    }
                },
                "required": ["relevant_paragraphs"]
            }
            prompt = f"""You are a paragraph selection tool that helps identify relevant sections of academic papers for information extraction tasks. You will be presented with numbered paragraphs from a scientific paper and a specific information extraction goal.

Your task is to return paragraph numbers that contain information relevant to the extraction goal, including any paragraphs that contain contextual information necessary for proper interpretation.

Input Format:
1. Information Extraction Goal: [Specific type of information to be extracted, e.g., "Identify the taxa/species studied" or "Determine the geographic location of the conservation intervention"]
2. Numbered Paragraphs: [A sequence of numbered paragraphs from the paper]

Output Format:
Return a json object with a single key "relevant_paragraphs" containing an array of paragraph numbers, e.g.:
{{
"relevant_paragraphs": [1, 4, 7]
}}

Guidelines:
- Select paragraphs that contain direct information relevant to the extraction goal
- Include paragraphs that contain necessary context for understanding the relevant information
- If information appears in multiple paragraphs, include only the paragraph that presents it most clearly or completely
- Do not include paragraphs that merely repeat information that is better presented elsewhere in the selected paragraphs
- Do not explain your choices or provide additional commentary
- Include paragraphs even if they only partially address the extraction goal

Input:
Information Extraction Goal: '{extract_short_prompt}'

Numbered Paragraphs:

{sentences_str}"""

            messages = [{"role": "user", "content": prompt}]

            relevant_paragraphs = []  # Initialize with empty list

            tries = 1

            while tries <= 3:
                response_obj, response_stats, _ = llms.call_with_messages(None, messages, schema=schema, max_tokens=8192)

                stats.combine(response_stats)

                relevant_paragraphs = response_obj['relevant_paragraphs']

                # check that each num in relevant_paragraphs is in the range of the numbered_sentences
                if all([num in number_to_sentence for num in relevant_paragraphs]):
                    break

                tries += 1

                logging.error(f"Invalid response, retrying...")

            return [number_to_sentence[num] for num in relevant_paragraphs]

        # we group sentences in to groups of 2
        grouped_sentences = [all_sentences[i:i + 2] for i in range(0, len(all_sentences), 2)]

        # further group the grouped sentences into groups of 10
        grouped_sentences = [grouped_sentences[i:i + 10] for i in range(0, len(grouped_sentences), 10)]

        # we process the grouped sentences in parallel
        tasks = executor.map(process_window, grouped_sentences)

    chosen_sentences = []

    for result in tasks:
        for group in result:
            for sent in group:
                chosen_sentences.append(sent)

    # make chosen_sentences unique
    chosen_sentences = list(set(chosen_sentences))

    if len(chosen_sentences) == 0:
        logging.error(f"No sentences found for paper {paper.title}")
        return None
    else:
        # create prompt for extracting data
        reasoning_extract_schema = {
            "type": "object",
            "properties": {
                "reasoning": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "statement": {"type": "string"},
                            "supporting_sentences": {
                                "type": "array",
                                "items": {
                                    "type": "integer"
                                },
                                "minItems": 0
                            }
                        },
                        "required": ["statement", "supporting_sentences"]
                    }
                },
                "data": extract_schema
            },
            "required": ["reasoning", "data"]
        }

        chosen_sentences_str = "\n".join([f"#{num}: '{sent}'" for num, sent in enumerate(chosen_sentences, 1)])

        extract_prompt = f"""You are an expert at evidence synthesis and systematic reviewing of academic literature. Your task is to carefully extract specific information from provided text, following a systematic and transparent process.

Requirements:
- Analyze the text methodically, considering both explicit statements and implicit information
- Pay attention to qualifying statements, uncertainties, and contextual details
- Be precise in distinguishing between different types of evidence (e.g., direct observations vs. inferences)
- Flag any ambiguities or uncertainties in your extraction
- Maintain academic rigor in your interpretation

Data Extraction Goal: '{extract_long_prompt}'

Text to Analyze:

{chosen_sentences_str}

Please structure your response in json as follows, taking statements directly from your reasoning along with the numerical ids of the supporting sentences from the text. Use as few sentences as possible to support each statement, and avoid redundancy.
{{
"reasoning": [
    {{
        "statement": "Thought 1 - Initial observation"
        "supporting_sentences": [1, 4]
    }},
    {{
        "statement": "Thought 2 - Contextual information"
        "supporting_sentences": [7]
    }},
    ...
],
"data": { extract_prompt_schema}
}}
"""
        messages = [{"role": "user", "content": extract_prompt}]

        if number_of_answers > 1:
            # here we are calling the LLM multiple times and aggregating the output. For extraction nodes this can only happen 
            # for inclusions (which are response_obj['data']['inculde'] being boolean true or false) and we return the majority
            # along with the number of votes (we know the total number of votes from the number_of_answers field)
            raw_responses = llms.call_with_messages(None, messages, schema=reasoning_extract_schema, n_completions=number_of_answers, max_tokens=8192)
            inclusion_votes = {"true": 0, "false": 0}

            responses = []

            # Make multiple LLM calls
            for response_tuple in raw_responses:
                response, response_stat, _ = response_tuple
                stats.combine(response_stat)
                responses.append(response)
                
                # Count votes for inclusion if this is an inclusion extraction
                if 'include' in response['data']:
                    if response['data']['include']:
                        inclusion_votes["true"] += 1
                    else:
                        inclusion_votes["false"] += 1

            # Determine the majority response for inclusion questions
            if 'include' in responses[0]['data']:
                # This is an inclusion extraction, determine the majority
                if inclusion_votes["true"] > inclusion_votes["false"]:
                    majority_vote = True
                else:
                    # In case of a tie or more "false" votes, go with false
                    majority_vote = False
                
                # Find a response with the majority vote
                majority_response = None
                for resp in responses:
                    if resp['data']['include'] == majority_vote:
                        majority_response = resp
                        break
                
                # Use the majority response
                response_obj = majority_response
                
                # Add vote information to the response
                response_obj['votes'] = inclusion_votes["true"] if majority_vote else inclusion_votes["false"]
            else:
                # Not an inclusion extraction, just use the first response
                response_obj = responses[0]
        else:
            response_obj, response_stats, _ = llms.call_with_messages(None, messages, schema=reasoning_extract_schema, max_tokens=8192)
            stats.combine(response_stats)

        for key, value in response_obj['data'].items():
            if isinstance(value, list):
                response_obj['data'][key] = list(set(value))

        # add "supporting_sentences" to the response object
        response_obj['supporting_sentences'] = chosen_sentences

        return response_obj