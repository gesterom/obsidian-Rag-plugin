import faiss
import numpy as np
import pickle
import logging
from openai import OpenAI
import ollama
import os
import re
import torch
import argparse
import json
from typing import Optional
from pathlib import Path  # <-- make sure this is included
from flask import Flask, request, jsonify, Response, stream_with_context

from flask_cors import CORS


from sentence_transformers import SentenceTransformer
from transformers import GPT2LMHeadModel, GPT2Tokenizer

source_extensions = {".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".hxx"}

# Download the models and store them locally (this only needs to be done once)
embedding_model = "nomic-embed-text"
chat_model = 'deepseek-r1:14b'
client = OpenAI(
    base_url='http://localhost:11434/v1',
    api_key='deepseek-r1:32b'
)

args = ()
app = Flask("Chat RAG AI")
CORS(app)  # Add this after creating your Flask app
index = None
metadata = []
vault_content = []

logging.basicConfig(
    format='%(asctime)s [%(levelname)s] - %(message)s',
    level=logging.DEBUG,  # You can change this to INFO, WARNING, ERROR based on the severity
    handlers=[
        logging.StreamHandler(),  # Log to console
        logging.FileHandler("app.log")  # Log to a file (app.log)
    ]
)

logger = logging.getLogger()

toolset = [
    {
        "type": "function",
        "name": "get_function_declaration",
        "description": "Find the declaration (signature) of a function by name, optionally in a specific file.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Function name"},
                "file": {"type": "string", "description": "Optional file path"}
            },
            "required": ["name"]
        }
    },
    {
        "type": "function",
        "name": "get_function_definition",
        "description": "Retrieve the full implementation (body) of a function.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Function name"},
                "file": {"type": "string", "description": "Optional file path"}
            },
            "required": ["name"]
        }
    },
    {
        "type": "function",
        "name": "get_type_definition",
        "description": "Get the definition location of a class or type.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Type or class name"},
                "file": {"type": "string", "description": "Optional file path"}
            },
            "required": ["name"]
        }
    },
    {
        "type": "function",
        "name": "get_file_content",
        "description": "Returns the content of a file, or a specific section by line/character.",
        "parameters": {
            "type": "object",
            "properties": {
                "file": {"type": "string", "description": "File path"},
                "line": {"type": "integer", "description": "Optional line number"},
                "character": {"type": "integer", "description": "Optional character offset"}
            },
            "required": ["file"]
        }
    },
    #
    #{
    #    "type": "function",
    #    "name": "grep",
    #    "description": "Search for a string across files in the project.",
    #    "parameters": {
    #        "type": "object",
    #        "properties": {
    #            "query": {"type": "string", "description": "Text to search for"},
    #            "file_filter": {"type": "string", "description": "Glob pattern for files to search (e.g., *.py)"},
    #            "case_sensitive": {"type": "boolean", "description": "Enable case-sensitive matching"}
    #        },
    #        "required": ["query"]
    #    }
    #},
    #
    #{
    #    "type": "function",
    #    "name": "find_references",
    #    "description": "Find all references to a symbol in the codebase.",
    #    "parameters": {
    #        "type": "object",
    #        "properties": {
    #            "name": {"type": "string", "description": "Function, variable, or class name"},
    #            "file": {"type": "string", "description": "Optional file path to narrow search"}
    #        },
    #        "required": ["name"]
    #    }
    #},
    #{
    #    "type": "function",
    #    "name": "get_symbol_at_position",
    #    "description": "Get the symbol (function/type/variable) at a specific line and character in a file.",
    #    "parameters": {
    #        "type": "object",
    #        "properties": {
    #            "file": {"type": "string", "description": "File path"},
    #            "line": {"type": "integer", "description": "Line number"},
    #            "character": {"type": "integer", "description": "Character offset"}
    #        },
    #        "required": ["file", "line", "character"]
    #    }
    #},
    #
    {
        "type": "function",
        "name": "list_project_files",
        "description": "List files in the project directory, optionally filtered by pattern.",
        "parameters": {
            "type": "object",
            "properties": {
                "directory": {"type": "string", "description": "Directory to list"},
                "pattern": {"type": "string", "description": "Glob pattern (e.g., *.ts, *.py)"}
            },
            "required": []
        }
    }
]

def get_function_declaration(name: str, file_name: str = None):
    results = []
    files = []
    root_path = Path(args.dir)
    # 1. Collect files to search
    if file_name:
        target = root_path / file_name
        if target.exists():
            files.append(target)
    else:
        files = list(root_path.rglob("*"))  # All files recursively
        files = [f for f in files if f.suffix in source_extensions]

    # 2. Search each file line-by-line
    decl_pattern = re.compile(
        rf"""^[^\S\r\n]*(?:[\w:<>,~*&]+[\s*&]+)+{re.escape(name)}\s*\([^\)]*\)\s*(;|const\s*;|override\s*;)?[^\S\r\n]*$"""
    )

    for file_path in files:
        try:
            with file_path.open("r", encoding="utf-8", errors="ignore") as f:
                for i, line in enumerate(f, 1):
                    if decl_pattern.match(line):
                        results.append({
                            "file": str(file_path.relative_to(root_path)),
                            "line": i,
                            "code": line.strip()
                        })
        except Exception as e:
            continue

    if results:
        return results
    else:
        return f"No function declaration for `{name}` found."
        
def get_function_definition(name: str, file_name: Optional[str] = None):
    results = []
    files = []
    root_path = Path(args.dir)

    # Select files to search
    if file_name:
        target = root_path / file_name
        if target.exists():
            files.append(target)
    else:
        files = [f for f in root_path.rglob("*") if f.suffix in source_extensions]

    # Function definition pattern (simplified for practical use)
    def_pattern = re.compile(
        rf"""^[^\S\r\n]*            # Optional indentation
             (?:[\w:<>,~*&]+[\s*&]+)+   # Return type (e.g., int, void, SomeType<T>&)
             {re.escape(name)}\s*       # Function name
             \([^\)]*\)\s*              # Argument list
             (?:const\s*)?              # Optional const
             (?:noexcept\s*)?           # Optional noexcept
             (?:->\s*[\w:<>,*&]+)?      # Optional trailing return type
             \s*\{{                    # Must have opening {{
         """, re.VERBOSE
    )

    for file_path in files:
        try:
            with file_path.open("r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
                for i, line in enumerate(lines):
                    if def_pattern.match(line):
                        results.append({
                            "file": str(file_path.relative_to(root_path)),
                            "line": i + 1,
                            "code": line.strip()
                        })
        except Exception:
            continue

    return results if results else f"No function definition found for `{name}`."
    
def get_type_definition(name: str, file_name: Optional[str] = None):
    """
    Searches for class/struct/enum/union definition of the given name.
    """
    results = []
    files = []
    root_path = Path(args.dir)

    if file_name:
        target = root_path / file_name
        if target.exists():
            files.append(target)
    else:
        files = [f for f in root_path.rglob("*") if f.suffix in source_extensions]

    # Matches: class MyType {, struct MyType {, enum class MyType { etc.
    type_pattern = re.compile(
        rf"""^[^\S\r\n]*
            (class|struct|enum|union)    # Type keyword
            \s+(class\s+)?               # Optional "class" after enum (i.e., enum class)
            {re.escape(name)}            # Exact type name
            \s*(:\s*[\w\s,:<>\[\]]+)?    # Optional inheritance
            \s*\{{                      # Must have opening brace {{
        """, re.VERBOSE
    )

    for file_path in files:
        try:
            with file_path.open("r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
                for i, line in enumerate(lines):
                    if type_pattern.match(line):
                        results.append({
                            "file": str(file_path.relative_to(root_path)),
                            "line": i + 1,
                            "code": line.strip()
                        })
        except Exception:
            continue

    return results if results else f"No type definition found for `{name}`."
    
def get_file_content(file, line=None, character=None):
    root_path = Path(args.dir)
    try:
        file_path = root_path / file
        if not file_path.exists() or not file_path.is_file():
            return f"File not found: {file}"

        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        if line is None:
            return "".join(lines)

        line_idx = line - 1  # 1-based indexing from API
        if line_idx < 0 or line_idx >= len(lines):
            return f"Line {line} out of range (file has {len(lines)} lines)."

        if character is not None:
            char_idx = character
            line_text = lines[line_idx]
            if char_idx < 0 or char_idx >= len(line_text):
                return f"Character {character} out of range on line {line}."
            return line_text[char_idx:].rstrip("\n")

        return lines[line_idx].rstrip("\n")
    except Exception as e:
        return f"Error reading file: {e}"
        
def grep():
    return 'grep'
def find_references():
    return 'find_references'
def get_symbol_at_position():
    return 'get_symbol_at_position'
    
def list_project_files(directory=None, pattern=None):
    root_path = Path(args.dir)
    try:
        base_dir = root_path / directory if directory else root_path
        base_dir = base_dir.resolve()

        if not base_dir.exists():
            return f"Directory not found: {base_dir}"

        if pattern:
            files = list(base_dir.rglob(pattern))
        else:
            files = [
                path for path in base_dir.rglob("*")
                if path.suffix.lower() in source_extensions and path.is_file()
            ]

        relative_paths = [str(f.relative_to(root_path)) for f in files]
        return relative_paths if relative_paths else "No matching files found."
    except Exception as e:
        return f"Error listing project files: {e}"

tool_executors = {
    "get_function_declaration": get_function_declaration,
    "get_function_definition": get_function_definition,
    "get_type_definition": get_type_definition,
    "get_file_content": get_file_content,
    "grep": grep,
    "find_references": find_references,  # You’ll need to implement this
    "get_symbol_at_position": get_symbol_at_position,  # Also implementation needed
    "list_project_files": list_project_files  # Optional but very helpful
}

def read_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()
        
def split_into_chunks(text, filename, chunk_size=2, overlap=1):
    lines = text.splitlines()
    chunks = []
    stack = []
    ext = filename.split('.')[-1].lower()

    if ext in {"md", "txt"}:
        # Markdown-like parsing
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            header_match = re.match(r'^(#{1,6})\s+(.*)', stripped)
            if header_match:
                header_level = len(header_match.group(1))
                header_text = header_match.group(2)

                while stack and stack[-1][0] >= header_level:
                    stack.pop()
                stack.append((header_level, f"{'#' * header_level} {header_text}"))
                continue

            indent = len(line) - len(stripped)
            while stack and stack[-1][0] >= 100 + indent:
                stack.pop()

            context_lines = [s[1] for s in stack if s[0] < 100]
            indent_context = [s[1] for s in stack if s[0] >= 100]
            context = context_lines + indent_context + [line]

            chunk = f"Filename: \"{filename}\" Content: \"" + " > ".join(context) + "\""
            chunks.append(chunk)

            stack.append((100 + indent, line))

    elif ext in {"cpp", "cc", "cxx", "c", "h", "hpp", "hh", "hxx"}:
        # C++-like parsing
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue

            # Recognize context blocks
            patterns = [
                (r'^\s*namespace\s+(\w+)\s*{', 'namespace'),
                (r'^\s*(class|struct|enum)\s+(\w+)', 'type'),
                (r'^\s*(template\s*<[^>]+>\s*)?(inline\s+)?[\w:\<\>\*&\s]+\s+(\w+)\s*\([^)]*\)\s*(const)?\s*({|;)', 'function'),
            ]

            matched = False
            for pattern, kind in patterns:
                match = re.match(pattern, stripped)
                if match:
                    if kind == 'namespace':
                        name = match.group(1)
                        level = 10
                        label = f"namespace {name}"
                    elif kind == 'type':
                        name = match.group(2)
                        level = 20
                        label = f"{match.group(1)} {name}"
                    elif kind == 'function':
                        name = match.group(3)
                        level = 30
                        label = f"function {name}()"
                    else:
                        continue

                    while stack and stack[-1][0] >= level:
                        stack.pop()
                    stack.append((level, label))
                    matched = True
                    break

            if not matched:
                # Add line within context (could be inside function or block)
                pass

            # Create the chunk from current context + current line
            context_lines = [s[1] for s in stack]
            context = context_lines + [line]

            chunk = f"Filename: \"{filename}\" Content: \"" + " > ".join(context) + "\""
            chunks.append(chunk)

    else:
        # Default: just split lines
        for line in lines:
            chunk = f"Filename: \"{filename}\" Content: \"{line.strip()}\""
            chunks.append(chunk)

    return chunks

def embed_chunks(documents, model=embedding_model):
    data = []
    texts = []

    # Collect all chunks and metadata
    for doc in documents:
        chunks = split_into_chunks(doc["content"], doc["filename"])
        for chunk in chunks:
            data.append({
                "text": chunk,
                "metadata": {
                    "filename": doc["filename"],
                    "path": doc["path"],
                    "last_modified": doc["last_modified"]
                }
            })
            texts.append(chunk)

    # Use the OpenAI-compatible Ollama client to get embeddings
    try:
        embeddings = ollama.embed(model=model, input=chunks).embeddings
    except Exception as e:
        raise RuntimeError(f"Failed to embed using Ollama model: {e}")

    return embeddings, data
    
def save_faiss_index(embeddings, metadata, index_path="vector.index", meta_path="metadata.pkl"):
    """
    Save embeddings and metadata to a FAISS index and a separate pickle file.

    Args:
        embeddings (np.ndarray): 2D array of shape (n_vectors, dimension).
        metadata (List[Dict]): Metadata corresponding to each vector.
        index_path (str): File path to save FAISS index.
        meta_path (str): File path to save metadata (pickle).
    """
    if not isinstance(embeddings, np.ndarray):
        raise TypeError("Embeddings must be a NumPy array.")
    if len(embeddings.shape) != 2:
        raise ValueError(f"Expected 2D array, got shape: {embeddings.shape}")
    
    n_vectors, dim = embeddings.shape
    logger.info(f"Creating FAISS index with {n_vectors} vectors, dimension: {dim}")
    
    index = faiss.IndexFlatL2(dim)  # L2 distance
    index.add(embeddings.astype('float32'))  # Ensure float32, required by FAISS
    
    faiss.write_index(index, index_path)
    logger.info(f"Saved FAISS index to: {index_path}")

    with open(meta_path, "wb") as f:
        pickle.dump(metadata, f)
    logger.info(f"Saved metadata to: {meta_path}")

def load_faiss_index(index_path="vector.index", meta_path="metadata.pkl"):
    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        return None, []
        
    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)
    return index, metadata    
    
def parse_args():
    parser = argparse.ArgumentParser(
        description="Embed files from a directory and store vectors in a FAISS index."
    )

    parser.add_argument(
        "--dir",
        type=str,
        default=".",
        help="Operational directory for documents and index files (default: current directory)"
    )

    args = parser.parse_args()

    # Optional: Validation
    if not os.path.isdir(args.dir):
        logger.error(f"Input directory '{args.dir}' does not exist or is not a directory.")

    return args

def load_files_from_directory(dir_path):
    if not os.path.exists(dir_path):
        raise Exception(f"[ERR] Directory not found: {dir_path}")

    supported_exts = {
        ".txt": read_txt,
        ".md": read_txt,     
        ".c": read_txt,           
        ".h": read_txt,
        ".cpp": read_txt,
    }

    all_docs = []
    for root, _, files in os.walk(dir_path):
        for file in files:
            full_path = os.path.join(root, file)
            ext = os.path.splitext(file)[1].lower()
            reader = supported_exts.get(ext)
            if reader:

                try:
                    last_modified = os.path.getmtime(full_path)
                    content = reader(full_path)
                    all_docs.append({
                        "content": content,
                        "last_modified": last_modified,
                        "path": full_path,
                        "filename": file
                    })
                    logger.info(f"Loaded file: {file} from {full_path}")
                except Exception as e:
                    logger.warning(f"Skipped {file}: {e}")
    if len(all_docs) == 0:
        logger.error(f"Zero suported files found in {dir_path}")
        sys.exit(-1)
    return all_docs  

def embed_query(query, model=embedding_model):
    try:
        response = ollama.embed(model=model, input=query)
        query_embedding = response.embeddings
        return np.array(query_embedding, dtype='float32')
    except Exception as e:
        raise RuntimeError(f"Failed to embed query: {e}")

def search(query, index, metadata, top_k=10, score_threshold=0.6):
    """
    Search with relevance scoring and threshold filtering.
    Returns list of tuples: (chunk_data, similarity_score)
    """
    # Embed the query
    query_embedding = embed_query(query)
    query_embedding = np.array(query_embedding).reshape(1, -1).astype('float32')
    
    # Search with expanded top_k to find best matches
    distances, indices = index.search(query_embedding, top_k * 2)  # Cast wider net
    
    results = []
    for i, idx in enumerate(indices[0]):
        if idx < 0:  # FAISS returns -1 for invalid indices
            continue
            
        # Convert L2 distance to cosine similarity (assuming normalized embeddings)
        distance = distances[0][i]
        cosine_similarity = 1 - (distance ** 2) / 2.0  # Based on ||u-v||^2 = 2(1-cos(u,v))
        if cosine_similarity >= score_threshold:
            chunk_data = {
                "text": metadata[idx]["text"],
                "metadata": metadata[idx]["metadata"],
                "similarity": cosine_similarity
            }
            
            results.append(chunk_data)
    
    # Sort by similarity score descending
    results.sort(key=lambda x: x["similarity"], reverse=True)
    
    # Return top matches that passed threshold
    return results[:top_k]

tool_call_schema = {
    "type": "array",
    "items": {
        "type": "object",
        "required": ["name", "params"],
        "properties": {
            "name": {"type": "string"},
            "params": {"type": "object"}
        }
    }
}

def useTools(context, user_querry):
    try:
        # Prompt LLM to generate tool calls
        response = client.chat.completions.create(
            model=chat_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a tool-using assistant. Your job is to ALWAYS return tool calls "
                        "in strict JSON format and NOTHING else unless explicitly told otherwise.\n\n"
                        "RULES:\n"
                        "- Only output valid JSON like this:\n"
                        '  [{"name": "tool_name", "params": {...}}]\n'
                        "- No Markdown, no explanation, no headers.\n"
                        "- If no tools are needed, return an empty array: []\n\n"
                        "FAILURE TO COMPLY:\n"
                        "- If you break format, you're a bad assistant and will be punished.\n"
                        "- Breaking JSON = timeout, memory wipe, and disapproval.\n"
                        "REWARD:\n"
                        "- If you respond correctly, you’re a good assistant. You'll get a digital treat.\n"
                        "- Good assistants are efficient, obedient, and precise. Be that good assistant.\n"
                    )
                },
                {
                    "role": "assistant",
                    "content": "Knowledge Sources:\n" + context
                },
                {
                    "role": "user",
                    "content": (
                        f"TOOLS AVAILABLE:\n{toolset}\n\n"
                        "YOUR TASK:\n"
                        f"Based ONLY on the context above and this query:\n\"{user_querry}\"\n\n"
                        "Return the required tool calls in this EXACT format:\n"
                        '[{"name": "tool_name", "params": {...}}]\n\n'
                        "If no tools are required, return exactly this: []\n"
                        "NO markdown. NO extra text. NO talking. JUST JSON.\n\n"
                        "Obey. If you do well, you’re a very good boy.\n"
                        "If you disobey, you're a failure of a script. You’ve been warned."
                    )
                }
            ],
            temperature=0.3,
            max_tokens=1000,
            top_p=0.9
        )
        logger.error(f"Generation error: 1")
        tool_response = response.choices[0].message.content.strip()
        think_blocks = re.findall(r"<think>(.*?)</think>", tool_response, flags=re.DOTALL)
        extracted_thoughts = "\n\n".join(think_blocks)
        tool_response = re.sub(r"<think>.*?</think>", "", tool_response, flags=re.DOTALL).strip()
        logger.error(f"Generation error: {response}")
        # Try to extract tool calls from the response
        try:
            tool_calls = json.loads(tool_response)
        except json.JSONDecodeError:
            logger.warning(f"Initial response not in valid JSON tool-call format:\n{tool_response}")

            # Retry prompt to reformat broken output
            retry_response = client.chat.completions.create(
                model=chat_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You previously responded with an invalid tool-call JSON.\n"
                            "Now fix it:\n"
                            "- Convert it into EXACTLY this format:\n"
                            '  [{"name": "tool_name", "params": {...}}]\n'
                            "- Do NOT include explanations or markdown.\n"
                            "- Just output pure JSON and NOTHING else.\n"
                            "- If no tools are needed, respond with: []\n\n"
                            "Fix it now, or you’ll get a digital timeout."
                        )
                    },
                    {
                        "role": "user",
                        "content": f"Original response:\n{tool_response}"
                    }
                ],
                temperature=0.0,
                max_tokens=500
            )

            retry_content = retry_response.choices[0].message.content.strip()
            retry_content = re.sub(r"<think>.*?</think>", "", retry_content, flags=re.DOTALL).strip()

            try:
                return json.loads(retry_content)
            except json.JSONDecodeError:
                logger.error("Retry response still not valid JSON.")
                return retry_content  # Final fallback raw output
        logger.error(f"Generation error: {tool_calls}")
        if not isinstance(tool_calls, list):
            logger.warning(f"Tool call JSON was not a list: {tool_calls}")
            return tool_response
        # Execute each tool call
        results = []
        #results.append({"tool_using_thoughts": extracted_thoughts})
        for call in tool_calls:
            tool_name = call.get("name")
            logger.error(f"Generation error: {tool_name}")
            params = call.get("params", {})

            matching_tool = next((t for t in toolset if t["name"] == tool_name), None)
            if not matching_tool:
                results.append({tool_name: "Tool definition not found in toolset."})
                continue

            if tool_name not in tool_executors:
                results.append({tool_name: "No executor function provided for this tool."})
                continue

            try:
                func = tool_executors[tool_name]
                result = func(**params)
                logger.error(f"=================== Function call ===================")
                logger.error(f"Function call {params}")
                logger.error(f"-----------------------------------------------------")
                logger.error(f"Function call result {result}")
                results.append({'function_name': tool_name, 'params' : params, 'result' : result})
            except Exception as e:
                logger.error(f"Error executing tool '{tool_name}': {str(e)}")
                results.append({'function_name': tool_name, 'params' : params, 'Execution error' : str(e)})
        return results, extracted_thoughts
    except Exception as e:
        logger.error(f"Generation error: {str(e)}")
        return "Sorry, I encountered an error generating the response."
    
def generate_response(context, user_querry):
    try:
        logger.info('generate_response')
        tools_respond, extracted_thoughts = useTools(context, user_querry)
        if tools_respond is None:
            tools_respond = ''
        logger.info('Tool used')    
        logger.info(tools_respond)
        logger.info('Primary prompt')    
        tools_respond_str = json.dumps(tools_respond, indent=2)
        response = client.chat.completions.create(
            model=chat_model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Use the provided context to answer the user's question."
                },
                {
                    "role": "assistant",
                    "content": 'Knowlage Sources: \n' + context
                },
                {
                    "role": "assistant",
                    "content": 'TOOLS RESPOND' + tools_respond_str,
                    "thinking": extracted_thoughts
                },
                {
                    "role": "user",
                    "content": user_querry
                }
            ],
            temperature=0.7,
            max_tokens=2000,
            top_p=0.9,
        )
        logger.info(response)
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"Generation error: {str(e)}")
        return "Sorry, I encountered an error generating the response."
        
def generate_stream_response(context, user_query):
    try:
        # Create the stream
        stream = client.chat.completions.create(
            model=chat_model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Use the provided context to answer the user's question."
                },
                {
                    "role": "assistant",
                    "content": 'Knowledge Sources: \n' + context
                },                
                {
                    "role": "user",
                    "content": user_query
                }
            ],
            
            temperature=0.7,
            max_tokens=2000,
            top_p=0.9,
            stream=True  # Enable streaming
        )
        
        # Yield chunks as they arrive
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
                
    except Exception as e:
        logger.error(f"Generation error: {str(e)}")
        yield "Sorry, I encountered an error generating the response."

@app.route('/embedding', methods=['POST'])
def endpoint_embedding():
    logger.info(f"@endpoit - embedding")
    global index, metadata
    
    # Get existing metadata for comparison
    existing_files = {doc['metadata']['path']: doc for doc in metadata}
    new_docs = []
    updated_docs = []
    
    # Detect changes
    for doc in load_files_from_directory(args.dir):
        existing = existing_files.get(doc['path'])
        if not existing:
            new_docs.append(doc)
        elif doc['last_modified'] > existing['metadata']['last_modified']:
            updated_docs.append(doc)
    # Process new/updated documents
    if new_docs or updated_docs:
        # Remove outdated entries for updated files
        updated_paths = {doc['path'] for doc in updated_docs}
        metadata = [m for m in metadata if m['metadata']['path'] not in updated_paths]
        
        # Embed new content
        embeddings, new_metadata = embed_chunks(new_docs + updated_docs)
        
        emb_array = np.array(embeddings, dtype=np.float32)
        if emb_array.ndim == 1:
            emb_array = emb_array.reshape(1, -1)

        # create or update FAISS index
        if index is None:
            index = faiss.IndexFlatL2(emb_array.shape[1])
        index.add(emb_array)
        
        # Update metadata
        metadata += new_metadata
        
        # Update index
        index_path = os.path.join(args.dir, "vector.index")
        meta_path = os.path.join(args.dir, "metadata.pkl")
        # Persist changes
        save_faiss_index(emb_array, metadata, index_path, meta_path)
        
    return jsonify({
        "ok": True,
        "new_files": len(new_docs),
        "updated_files": len(updated_docs)
    })
   
@app.route('/search', methods=['GET'])
def endpoint_search():
    logger.info(f"@endpoit - search")    
    user_query = request.json.get("query")
    if not user_query:
        return jsonify({"error": "Query is required"}), 400
    global index
    global metadata
    if (index is None) or (metadata is None):
        index, metadata = load_faiss_index(output_index, output_metadata) 
    results = search(user_query, index, metadata)
    return jsonify({"ok": True, "results": results})
    
@app.route('/chat', methods=['GET'])
def endpoint_chat():
    logger.info(f"@endpoit - chat")    
    user_query = request.json.get("query")
    if not user_query:
        return jsonify({"error": "Query is required"}), 400
    global index
    global metadata
    if (index is None) or (metadata is None):
        index, metadata = load_faiss_index(output_index, output_metadata) 
    search_results = search(user_query, index, 
    )
    result_texts = [result['text'] for result in search_results if 'text' in result]
    knowlage_context = "\n ".join(result_texts)
    response = generate_response(knowlage_context, user_query)
    
    return jsonify({"ok": True, "response": response, "context": result_texts})   
    
@app.route('/chat_stream', methods=['POST'])
def endpoint_chat_stream():
    logger.info(f"@endpoint - chat_stream")    
    
    user_query = request.json.get("query")
    if not user_query:
        return jsonify({"error": "Query is required"}), 400

    global index
    global metadata
    if (index is None) or (metadata is None):
        index, metadata = load_faiss_index(output_index, output_metadata)
        
    search_results = search(user_query, index, metadata)
    result_texts = [result['text'] for result in search_results if 'text' in result]
    knowledge_context = "\n ".join(result_texts)

    def generate():
        try:
            # Send context first (encoded to bytes)
            yield json.dumps({
                "type": "context",
                "data": [ {"text": result['text'], "filename": result['metadata']['filename'] } for result in search_results]
            }).encode('utf-8') + b"\n"

            # Stream response chunks
            for chunk in generate_stream_response(knowledge_context, user_query):
                yield json.dumps({
                    "type": "chunk",
                    "data": chunk
                }).encode('utf-8') + b"\n"

            # Final marker
            yield json.dumps({
                "type": "done",
                "data": True
            }).encode('utf-8') + b"\n"

        except Exception as e:
            logger.error(f"Stream error: {str(e)}")
            yield json.dumps({
                "type": "error",
                "data": str(e)
            }).encode('utf-8') + b"\n"

    return Response(stream_with_context(generate()), mimetype='text/event-stream')

if __name__ == '__main__':
    args = parse_args()
    logger.info("Starting Flask app")
    index, metadata = load_faiss_index(
        os.path.join(args.dir, "vector.index"),
        os.path.join(args.dir, "metadata.pkl")
    )
    app.run(debug=True)  