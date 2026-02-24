"""
Utility functions for the GraphRAG system.
"""

import html
import json
import re
import tiktoken
from typing import Any, List, Optional
from src.core.common.logger import logger

def clean_string(input_value: Any) -> str:
    if not isinstance(input_value, str):
        return input_value
    result = html.unescape(input_value.strip())
    result = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", result)
    return re.sub('[^A-Za-z0-9 ]', ' ', result.lower()).strip()

clean_str = clean_string

def split_string_by_multiple_delimiters(text: str, delimiters: List[str]) -> List[str]:
    if not delimiters:
        return [text]
    split_pattern = "|".join(re.escape(delimiter) for delimiter in delimiters)
    segments = re.split(split_pattern, text)
    return [segment.strip() for segment in segments if segment.strip()]

def is_float_regex(value: str) -> bool:
    return bool(re.match(r"^[-+]?[0-9]*\.?[0-9]+$", value))

def prase_json_from_response(response: str) -> dict:
    if not isinstance(response, str):
        return {}
    if not response or response.strip() == "":
        return {}
    
    # Try to find JSON block
    match = re.search(r'\{.*\}', response, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
            
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        logger.warning(f"JSON decoding failed for response: {response[:50]}...")
        return {}

def encode_string_by_tiktoken(content: str, model_name: str = "cl100k_base"):
    if not isinstance(content, str):
        content = str(content)
    ENCODER = tiktoken.get_encoding(model_name)
    tokens = ENCODER.encode(content)
    return tokens

def decode_string_by_tiktoken(tokens: list[int], model_name: str = "cl100k_base"):
    ENCODER = tiktoken.get_encoding(model_name)
    string = ENCODER.decode(tokens)
    return string

def truncate_str_by_token_size(input_str: str, max_token_size: int):
    if max_token_size <= 0:
        return None
    if not isinstance(input_str, str):
        input_str = str(input_str)
    tokens = encode_string_by_tiktoken(input_str)
    min_token = min(len(tokens), max_token_size)
    output_str = decode_string_by_tiktoken(tokens[:min_token])
    return output_str

def repair_json(json_str: str) -> str:
    """
    Attempt to repair a truncated or malformed JSON string by balancing brackets/braces.
    """
    json_str = json_str.strip()
    
    # If it seems to end with a trailing comma, remove it
    if json_str.endswith(","):
        json_str = json_str[:-1]
        
    stack = []
    for char in json_str:
        if char == '{':
            stack.append('}')
        elif char == '[':
            stack.append(']')
        elif char == '}' or char == ']':
            if stack:
                if stack[-1] == char:
                    stack.pop()
                
    # Append whatever is left in stack in reverse order
    while stack:
        json_str += stack.pop()
        
    return json_str

def list_to_quoted_csv_string(data: List[List[Any]], delimiter: str = ",") -> str:
    """
    Converts a 2D list to a CSV string with quoted values.
    """
    import csv
    import io
    
    output = io.StringIO()
    writer = csv.writer(output, delimiter=delimiter, quoting=csv.QUOTE_ALL)
    for row in data:
        writer.writerow(row)
    return output.getvalue().strip()

def truncate_list_by_token_size(list_data: List[Any], key: callable = None, max_token_size: int = 12000) -> List[Any]:
    """
    Truncate a list of items based on total token size of the string representation.
    """
    if max_token_size <= 0:
        return []
        
    current_token_size = 0
    truncated_list = []
    
    for item in list_data:
        if key:
            item_str = str(key(item))
        else:
            item_str = str(item)
            
        item_tokens = len(encode_string_by_tiktoken(item_str))
        
        if current_token_size + item_tokens > max_token_size:
            break
            
        truncated_list.append(item)
        current_token_size += item_tokens
        
    return truncated_list
