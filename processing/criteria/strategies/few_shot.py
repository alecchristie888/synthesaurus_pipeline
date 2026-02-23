import logging
import json
from time import sleep
import llms
import prompts
from papers import Paper
from typing import List, Tuple
from utils import Stats
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import random
import os

FEW_SHOT_CONFIGURATIONS = [
    #{"model_name": None, "shots": 5, "reasoning": True, "votes": 3}, # default model
    #{"model_name": None, "shots": 5, "reasoning": True}, # default model
    #{"model_name": None, "shots": 0, "reasoning": True}, # default model
    #{"model_name": None, "shots": 0, "reasoning": False}, # default model
    {"model_name": "google/gemini-2.0-flash-001", "shots": 10, "reasoning": True},
    {"model_name": None, "shots": 10, "reasoning": True}, # default model
    {"model_name": None, "shots": 10, "reasoning": False}, # default model
    {"model_name": "meta-llama/llama-3.3-70b-instruct", "shots": 10, "reasoning": True},
    {"model_name": "meta-llama/llama-3.3-70b-instruct", "shots": 10, "reasoning": False},
    {"model_name": "microsoft/phi-4", "shots": 10, "reasoning": True},
    {"model_name": "qwen/qwen-2.5-72b-instruct", "shots": 10, "reasoning": True},
    {"model_name": "openai/gpt-4o", "shots": 10, "reasoning": True},
    #{"model_name": "anthropic/claude-3.5-sonnet", "shots": 10, "reasoning": False},
    #{"model_name": "anthropic/claude-3.5-sonnet", "shots": 10, "reasoning": True},
    #{"model_name": "anthropic/claude-3.5-sonnet", "shots": 5, "reasoning": True},
    #{"model_name": "google/gemini-flash-1.5", "shots": 20, "reasoning": True},
    #{"model_name": "anthropic/claude-3.5-sonnet", "shots": 20, "reasoning": False},
    #{"model_name": "anthropic/claude-3.5-sonnet", "shots": 10, "reasoning": False},
    #{"model_name": "google/gemini-flash-1.5", "shots": 20, "reasoning": False},
    #{"model_name": "google/gemini-flash-1.5", "shots": 10, "reasoning": False},
    #{"model_name": "google/gemini-pro-1.5", "shots": 10, "reasoning": True},
    #{"model_name": "qwen/qwen-2.5-72b-instruct", "shots": 10, "reasoning": True},
    #{"model_name": "microsoft/phi-4", "shots": 10, "reasoning": True},
    #{"model_name": "qwen/qwen-2.5-72b-instruct", "shots": 10, "reasoning": True}
]

# returns all the configurations we can test
def few_shot_configurations(num_examples: int):
    return FEW_SHOT_CONFIGURATIONS

TRAINING_FOLDS = 4

def few_shot_train(config : dict, examples : List[Tuple[Paper,dict]], node, token_stats : Stats, debug_obj : dict):
    train_stats = {
        'accuracy': [],
        'tp': [],
        'tn': [],
        'fp': [],
        'fn': [],
        'errors': []
    }

    logging.info(f"Evaluating few-shot model {config} with {len(examples)} examples")

    # here we do cross validation and report the performance
    for fold in tqdm(range(TRAINING_FOLDS), total=TRAINING_FOLDS):
        train_examples = [ex for i, ex in enumerate(examples) if i % TRAINING_FOLDS != fold]
        test_examples = [ex for i, ex in enumerate(examples) if i % TRAINING_FOLDS == fold]
        results = []

        def run_test(example):
            paper, node_result_data = example
            train_debug_obj = {}
            test_example_included = node_result_data['data']['include']

            try:
                result = few_shot_test(config, {}, paper, node, token_stats, train_debug_obj, train_examples)
            except Exception as e:
                logging.error(f"Error in few-shot test: {e}")
                return None

            # DEBUG
            # we create a sanitised model config, which is all the values concatenated
            # with underscores and non-file friendly characters removed. If the value is binary
            # then we just do the key name if it is true and nothing if it is false
            model_config_sanitised = ""
            for k, v in config.items():
                if type(v) == bool:
                    if v:
                        model_config_sanitised += f"{k}_"
                else:
                    model_config_sanitised += f"{v}_"
            # sanitise the model name
            model_config_sanitised = model_config_sanitised.replace("/", "_")

            train_debug_obj["config"] = config
            train_debug_obj["ground_response"] = node_result_data['data']
            # find the number of files in the debug directory for this model
            num_files = len([f for f in os.listdir("debug") if f.startswith(f"debug_{model_config_sanitised}_fold_{fold}")])
            with open(f"debug/debug_{model_config_sanitised}_fold_{fold}_{num_files}.json", "w") as f:
                json.dump(train_debug_obj, f, indent=5)

            return (paper, test_example_included, result['data']['include'])

        with ThreadPoolExecutor() as executor:
            futures = [executor.submit(run_test, e) for e in test_examples]
            for f in tqdm(as_completed(futures), total=len(test_examples)):
                results.append(f.result())

        fold_accuracy = 0
        fold_tp = 0
        fold_tn = 0
        fold_fp = 0
        fold_fn = 0

        errors = 0

        for r in results:
            if r is None:
                errors += 1

        results = [r for r in results if r is not None]

        # now we can compute the accuracy
        for (_, test_example_included, result) in results:
            if test_example_included == result:
                fold_accuracy += 1
                if test_example_included:
                    fold_tp += 1
                else:
                    fold_tn += 1
            else:
                if test_example_included:
                    fold_fn += 1
                else:
                    fold_fp += 1

        train_stats['accuracy'].append(fold_accuracy)
        train_stats['tp'].append(fold_tp)
        train_stats['tn'].append(fold_tn)
        train_stats['fp'].append(fold_fp)
        train_stats['fn'].append(fold_fn)
        train_stats['errors'].append(errors)

    result = {
        "score": sum(train_stats['accuracy']),
        "tp": sum(train_stats['tp']),
        "tn": sum(train_stats['tn']),
        "fp": sum(train_stats['fp']),
        "fn": sum(train_stats['fn']),
        "errors": sum(train_stats['errors']),
        "params": None
    }

    return result

schema = {
                "type": "object",
                "properties": {
                    "reasoning": {"type": "string"},
                    "data": {
                        "type": "object",
                        "properties": {
                            "include": {"type": "boolean"},
                        },
                        "required": ["include"],
                        "additionalProperties": False
                    },
                },
                "required": ["reasoning", "data"],
                "additionalProperties": False
            }

MAX_EXAMPLES = 10

def few_shot_test(config : dict, params: dict, paper, node, stats : Stats, debug_obj : dict, examples : List[Tuple[Paper,dict]]=[]):
    criteria_prompt = node['criteria_inclusion']

    # examples is all labelled examples, we need to create a smaller balanced set
    example_included = []
    example_excluded = []

    num_examples = config.get("shots", 0)
    reasoning_mode = config.get("reasoning", True)
    num_votes = node['number_of_answers']

    # we try to include MAX_SAMPLES/2 of each included/excluded
    for (example_paper, node_result_data) in examples:
        if reasoning_mode:
            resp_obj = {"reasoning": node_result_data['reasoning'], "data": node_result_data['data']}
        else:
            resp_obj = {"data": node_result_data['data']}
        included = node_result_data['data']['include']
        if included and len(example_included) < num_examples//2:
            example_included.append((example_paper, resp_obj))
        elif not included and len(example_excluded) < num_examples//2:
            example_excluded.append((example_paper, resp_obj))

    example_papers = example_included + example_excluded

    rng = random.Random(42)
    rng.shuffle(example_papers)

    if reasoning_mode:
        messages = prompts.criteria_meta_prompt_few_shot_reasoning(criteria_prompt, paper.title, paper.abstract, example_papers)
    else:
        messages = prompts.criteria_meta_prompt_few_shot_include_only(criteria_prompt, paper.title, paper.abstract, example_papers)

    if num_votes is None:
        # single pass
        response_obj, response_stats, response_log = llms.call_with_messages(
            config.get("model_name", None),
            messages,
            schema=schema
        )

        debug_obj["messages"] = messages
        debug_obj["response"] = response_log["response"].choices[0].message.content

        stats.combine(response_stats)

        if 'data' in response_obj and 'include' in response_obj['data']:
            debug_obj['include'] = response_obj['data']['include']

        if 'reasoning' in response_obj:
            debug_obj['reasoning'] = response_obj['reasoning']

        return response_obj
    else:
        # voting pass
        responses = llms.call_with_messages(
            config.get("model_name", None),
            messages,
            schema=schema,
            n_completions=num_votes
        )

        response_objs = [response[0] for response in responses]
        response_stats = [response[1] for response in responses]
        response_logs = [response[2] for response in responses]

        for response_stat in response_stats:
            stats.combine(response_stat)

        # vote
        include_votes = sum([1 for response_obj in response_objs if response_obj['data']['include']])
        exclude_votes = num_votes - include_votes

        # if there is a disagreement (that is either are not zero) then log the reasoning for each vote
        if include_votes != 0 and exclude_votes != 0:
            # we also want to log this out to a disagreements.log in json
            with open("disagreements.log", "a") as f:
                f.write(json.dumps({
                    "title": paper.title,
                    "include_votes": include_votes,
                    "exclude_votes": exclude_votes,
                    "votes": [response_obj['data']['include'] for response_obj in response_objs],
                    "response_texts": [r["response"].choices[0].message.content for r in response_logs],
                    "reasonings": [response_obj['reasoning'] for response_obj in response_objs if 'reasoning' in response_obj]
                }) + "\n")

        # we pick the first reasoning that matches the majority vote
        is_include = include_votes > exclude_votes

        returned_response = None

        for response_obj in response_objs:
            if response_obj['data']['include'] == is_include:
                returned_response = response_obj
                break

        if is_include:
            response_obj['votes'] = include_votes
        else:
            response_obj['votes'] = exclude_votes

        debug_obj["messages"] = messages
        debug_obj["responses"] = response_objs
        debug_obj["response"] = returned_response
        
        return response_obj