import logging
from openai import OpenAI
from typing import List, Dict
from enum import Enum
import os
import requests
import threading
import json
from json.decoder import JSONDecodeError
from jsonschema import validate
import tomllib  # Replace configparser with tomllib
from utils import Stats
import utils
import random
import sys

logging.getLogger("openai").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)

# all providers are in a providers.toml file
try:
    with open("providers.toml", "rb") as f:  # tomllib requires binary mode
        config = tomllib.load(f)
except Exception as e:
    logging.error(f"Failed to load providers.toml: {e}")
    config = {}

# mapping of model names to the appropriate OpenAI client and model name
MODELS = {
    # our default, local model
    None: {
        "provider": "local",
        "model_name": "deeseek-r1-llama-3.3-70b",
        "concurrency": 10,
        "extra_body_params": {"cache_prompt": True},
        "deepseek_llamacpp": True
    },
    "google/gemini-2.5-pro-exp-03-25:free": {
        "provider": "openrouter",
        "model_name": "google/gemini-2.5-pro-exp-03-25:free",
        "concurrency": 1
    },
    "google/gemini-2.0-flash-exp:free": {
        "provider": "openrouter",
        "model_name": "google/gemini-2.0-flash-exp:free",
        "concurrency": 1
    },
    "google/gemini-2.0-flash-001": {
        "provider": "openrouter",
        "model_name": "google/gemini-2.0-flash-001",
        "concurrency": 5
    },
    "google/gemini-flash-1.5": {
        "provider": "openrouter",
        "model_name": "google/gemini-flash-1.5",
        "concurrency": 5
    },
    "google/gemini-pro-1.5": {
        "provider": "openrouter",
        "model_name": "google/gemini-pro-1.5",
        "concurrency": 5
    },
    "qwen/qwen-2.5-72b-instruct": {
        "provider": "openrouter",
        "model_name": "qwen/qwen-2.5-72b-instruct",
        "concurrency": 5
    },
    "meta-llama/llama-3.3-70b-instruct": {
        "provider": "openrouter",
        "model_name": "meta-llama/llama-3.3-70b-instruct",
        "concurrency": 5
    },
    "qwen/qwq-32b-preview": {
        "provider": "openrouter",
        "model_name": "qwen/qwq-32b-preview",
        "concurrency": 5
    },
    "microsoft/phi-4": {
        "provider": "openrouter",
        "model_name": "microsoft/phi-4",
        "concurrency": 5
    },
    "openai/o1-mini": {
        "provider": "openrouter",
        "model_name": "openai/o1-mini",
        "concurrency": 1
    },
    "openai/o3-mini": {
        "provider": "openrouter",
        "model_name": "openai/o3-mini",
        "concurrency": 1
    },
    "openai/o3-mini-high": {
        "provider": "openrouter",
        "model_name": "openai/o3-mini-high",
        "concurrency": 1
    },    
    "openai/gpt-4o-mini": {
        "provider": "openai",
        "model_name": "gpt-4o-mini",
        "concurrency": 5
    },
    "openai/gpt-4o": {
        "provider": "openai",
        "model_name": "gpt-4o",
        "concurrency": 1
    },
    "anthropic/claude-3.7-sonnet": {
        "provider": "openrouter",
        "model_name": "anthropic/claude-3.7-sonnet",
        "concurrency": 1
    },
    "anthropic/claude-3.7-sonnet:thinking": {
        "provider": "openrouter",
        "model_name": "anthropic/claude-3.7-sonnet:thinking",
        "concurrency": 1
    },
    "anthropic/claude-3.5-sonnet": {
        "provider": "openrouter",
        "model_name": "anthropic/claude-3.5-sonnet:beta",
        "concurrency": 1
    },
    "microsoft/wizardlm-2-8x22b": {
        "provider": "openrouter",
        "model_name": "microsoft/wizardlm-2-8x22b",
        "concurrency": 5
    },
    "deepseek/deepseek-r1": {
        "provider": "openrouter",
        "model_name": "deepseek/deepseek-r1:free",
        "schema_fallback": True,
        "concurrency": 1,
        "extra_body_params": {
            'provider': {
                'order': [
                    'Together'
                ],
            }
        }
    }
}

# for each model we instantiate a semaphore to limit the number of concurrent requests
MODEL_SEMPAHORES = {model: threading.Semaphore(MODELS[model]["concurrency"]) for model in MODELS}

# for each endpoint we also instantiate a semaphore to limit the number of concurrent requests
ENDPOINT_SEMAPHORES = {}

for provider in config:
    base_urls = config[provider]["base_urls"]
    for base_url in base_urls:
        ENDPOINT_SEMAPHORES[base_url] = threading.Semaphore(config[provider]["concurrency"] // len(base_urls))

def get_client(model_type: str):
    model_data = MODELS[model_type]
    provider = model_data["provider"]
    model = model_data["model_name"]
    api_key = config[provider]["api_key"]

    if provider in ["openrouter", "openai", "local"]:
        base_urls = config[provider]["base_urls"]
        base_urls_copy = base_urls.copy()
        random.shuffle(base_urls_copy)
        for base_url in base_urls_copy:
            endpoint_semaphore = ENDPOINT_SEMAPHORES[base_url]
            if endpoint_semaphore.acquire(blocking=False):
                return OpenAI(base_url=base_url, api_key=api_key, timeout=480), model, endpoint_semaphore
    else:
        raise ValueError(f"Unknown provider {provider}")

def call_with_prompt(model_type: str, prompt: str, **kwargs):
    messages = [{"role": "user", "content": prompt}]
    return call_with_messages(model_type, messages, **kwargs)

def call_with_messages(model_type: str, messages: List[Dict[str, str]], n_completions = 1, json_mode: bool = False, schema: dict = None, logprobs: bool = False, top_logprobs: int = 0, max_tokens: int = 0, temperature : float = 0.7):
    model_semaphore = MODEL_SEMPAHORES[model_type]
    model_semaphore.acquire()

    client, model, endpoint_semaphore = get_client(model_type)
    responses = []

    try:
        for completion in range(n_completions):
            max_retries = 3
            attempt = 0
            
            while attempt < max_retries:
                try:
                    model_params = MODELS[model_type]

                    # if we're using the deepseek_llamacpp model, we must add an empty system prompt to the front of messages
                    if "deepseek_llamacpp" in model_params:
                        messages = [{"role": "system", "content": ""}] + messages

                    params = {
                        "model": model,
                        "messages": messages,
                        "temperature": temperature
                    }

                    # some models have a fixed temperature
                    if "temperature" in model_params:
                        params["temperature"] = model_params["temperature"]

                    if "extra_body_params" in model_params:
                        params["extra_body"] = model_params["extra_body_params"]

                    if max_tokens > 0:
                        params["max_tokens"] = max_tokens

                    if logprobs:
                        params["logprobs"] = True
                        params["top_logprobs"] = top_logprobs

                    if json_mode:
                        params["response_format"] = {"type": "json_object"}

                    if "deepseek_llamacpp" in model_params:
                        extra_body = params.get("extra_body", {})
                        # get grammar from schema
                        grammar = convert_schema_to_grammar(json.dumps(schema))
                        extra_body["grammar"] = grammar
                        params["extra_body"] = extra_body
                    elif schema:
                        if not model_params.get("schema_fallback", False):
                            params["response_format"] = {"type": "json_schema", "json_schema": {
                                "name": "response",
                                "strict": True,
                                "schema": schema
                            }}
                        else:
                            params["response_format"] = {"type": "json_object"}

                    response = client.chat.completions.create(
                        **params
                    )

                    log_obj = {"response": response}

                    if response.choices is None or len(response.choices) == 0:
                        logging.error(f"Error in call_with_messages: {response}")

                    # temp debugging. Log the response to responses.log (in JSON lines format)
                    with open("responses.log", "a") as f:
                        f.write(json.dumps(response.choices[0].message.content) + "\n")

                    if "deepseek_llamacpp" in model_params:
                        full_message = response.choices[0].message.content
                        think_start = full_message.find("<think>")
                        think_end = full_message.find("</think>")
                        think = full_message[think_start:think_end + len("</think>")]
                        log_obj["think"] = think
                        try:
                            json_obj = json.loads(full_message[think_end + len("</think>"):])
                        except JSONDecodeError as e:
                            logging.error(f"JSONDecodeError in call_with_messages: {full_message[think_end + len('</think>'):]}")
                            raise
                    else:
                        if len(response.choices) == 0 or response.choices[0].message is None or response.choices[0].message.content is None:
                            logging.error(f"Error in call_with_messages: {response}")
                        try:
                            # if we have schema_fallback then we need to check that the returned json matches the schema and abort
                            # if it does not (so we will retry)
                            if schema and model_params.get("schema_fallback", False):
                                json_obj = json.loads(response.choices[0].message.content)
                                validate(json_obj, schema)
                            else:
                                json_obj = json.loads(response.choices[0].message.content)
                        except JSONDecodeError as e:
                            logging.error(f"JSONDecodeError in call_with_messages: {response.choices[0].message.content}")
                            raise

                    stats = Stats()
                    stats.tokens_processed += response.usage.prompt_tokens
                    stats.tokens_generated += response.usage.completion_tokens

                    responses.append((json_obj, stats, log_obj))
                    break
                except (TimeoutError, requests.exceptions.Timeout) as e:
                    attempt += 1
                    logging.error(f"Request timed out after 60 seconds (attempt {attempt}/{max_retries})")
                    if attempt >= max_retries:
                        raise
                except Exception as e:
                    attempt += 1
                    logging.error(f"Request failed with error: {str(e)} (attempt {attempt}/{max_retries})", exc_info=e)
                    if attempt >= max_retries:
                        raise
    finally:
        endpoint_semaphore.release()
        model_semaphore.release()

    if n_completions == 1:
        return responses[0]
    else:
        return responses

def convert_schema_to_grammar(json_schema: str) -> str:
    converter = utils.json_schema_to_grammar.SchemaConverter(
        prop_order={},
        allow_fetch=False,
        dotall=False,
        raw_pattern=False
    )

    converter.visit(json.loads(json_schema), 'json-schema')
    grammar = converter.format_grammar()

    # do the root gbnf grammar that handles the <think> and </think> tags
    base_rules = """
root ::= "<think>" [^<]+ "</think>" [\\n]* json-schema
"""

    rules = base_rules + grammar

    return rules