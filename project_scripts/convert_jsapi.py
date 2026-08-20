"""
Convert Adobe Campaign Classic JSAPI PDF into structured Markdown files.

Parses the 230-page JSAPI PDF and groups methods by schema namespace,
producing one .md file per schema (e.g., xtk_queryDef.md, nms_delivery.md).

Usage:
    python scripts/convert_jsapi.py

Output:
    documents/structured/  (one .md file per schema namespace)
"""

import os
import re
import sys
from collections import defaultdict
from pypdf import PdfReader

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
PDF_PATH = os.path.join(PROJECT_DIR, "documents", "Adobe_Campaign_Classic_JSAPI_Documentation.pdf")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "documents", "structured")


def extract_all_text(pdf_path):
    """Extract all text from the PDF, page by page."""
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append(text)
    return pages


def clean_text(text):
    """Clean up common PDF extraction artifacts."""
    # Remove page footers like "Page X of 230JSAPI-EN"
    text = re.sub(r'Page \d+ of \d+JSAPI-EN.*?\.htm\s*', '', text)
    # Remove copyright lines
    text = re.sub(r'© Copyright Neolane, \d+-\d+\s*', '', text)
    # Normalize whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def parse_methods(full_text):
    """Parse the full document text into individual method entries grouped by schema."""

    # Split by the consistent "Features Schema:" pattern to find method boundaries
    # Each method block typically ends with "Schema:xxx:yyyStatic: Yes/No"
    # The structure is: MethodName + Description + Signature + Params + Return + Features

    methods_by_schema = defaultdict(list)

    # Pattern to extract schema info: "Schema:namespace:nameStatic:" or "Schema:namespace:name\nStatic:"
    # We'll split the text into blocks between copyright markers too
    # The most reliable split: each method block contains "Features Schema:" or "Features \nSchema:"
    
    # First, let's find all method blocks. Each block ends with Schema info.
    # Split on the pattern right before a new method starts
    # Methods typically start with a capitalized method name followed by description
    
    # Strategy: find all "Schema:..." markers and work backwards to find method boundaries
    
    # Find all schema references with their positions
    schema_pattern = re.compile(
        r'Schema:(\w+:\w+?)(?:Static:|[\s\n])', re.MULTILINE
    )
    
    # Also handle the case where "Static:" is concatenated: "nms:deliveryStatic:"
    schema_pattern2 = re.compile(
        r'Schema:(\w+:\w+?)Static:', re.MULTILINE
    )
    
    # Combine all matches
    schema_matches = []
    for m in schema_pattern.finditer(full_text):
        schema_matches.append((m.start(), m.end(), m.group(1)))
    for m in schema_pattern2.finditer(full_text):
        schema_matches.append((m.start(), m.end(), m.group(1)))
    
    # Remove duplicates and sort by position
    schema_matches = list(set(schema_matches))
    schema_matches.sort(key=lambda x: x[0])
    
    if not schema_matches:
        print("WARNING: No schema patterns found in PDF text!")
        return methods_by_schema

    # Now split text into method blocks
    # Each method block ends at a schema reference
    # Find method blocks by looking between consecutive schema references
    
    # First, find all the "copyright" dividers which mark ends of method entries
    divider_pattern = re.compile(r'© Copyright Neolane.*?\n', re.DOTALL)
    divider_positions = [m.end() for m in divider_pattern.finditer(full_text)]
    
    # Build method blocks: text between consecutive dividers
    # Each block should contain one method entry with its schema
    all_blocks = []
    
    # Use divider positions to split
    if divider_positions:
        # First block: start to first divider
        start = 0
        for end_pos in divider_positions:
            block = full_text[start:end_pos].strip()
            if block:
                all_blocks.append(block)
            start = end_pos
        # Last block
        remaining = full_text[start:].strip()
        if remaining:
            all_blocks.append(remaining)
    else:
        all_blocks = [full_text]
    
    for block in all_blocks:
        block = clean_text(block)
        if not block or len(block) < 20:
            continue
        
        # Find schema in this block
        schema_match = schema_pattern2.search(block) or schema_pattern.search(block)
        if not schema_match:
            # This block might be intro text (E4X section, etc.)
            # Put it under a special "general" schema
            if len(block) > 50:
                methods_by_schema["general"].append({
                    "raw_text": block,
                    "method_name": "",
                    "is_intro": True
                })
            continue
        
        schema = schema_match.group(1)
        # Clean schema name: remove trailing "Static" if present
        schema = re.sub(r'Static$', '', schema)
        
        # Parse the method block
        method_info = parse_method_block(block, schema)
        if method_info:
            methods_by_schema[schema].append(method_info)
    
    return methods_by_schema


def parse_method_block(block, schema):
    """Parse a single method block into structured data."""
    
    lines = block.strip().split('\n')
    if not lines:
        return None
    
    # Method name is typically the first meaningful line
    method_name = ""
    description = ""
    signature = ""
    parameters = []
    return_values = []
    is_static = None
    is_const = None
    
    # Extract method name - it's the first non-empty line that looks like a method name
    first_line = lines[0].strip()
    
    # Check if it's a method name (capitalized word, no spaces, or camelCase)
    if re.match(r'^[A-Z][a-zA-Z0-9_]*$', first_line) or re.match(r'^[a-z][a-zA-Z0-9_.]*$', first_line):
        method_name = first_line
    elif re.match(r'^[A-Z]', first_line):
        # Might be method name followed by description on same line
        parts = re.split(r'(?<=[a-z])(?=[A-Z][a-z])|(?<=\))(?=[A-Z])', first_line, maxsplit=1)
        if len(parts) > 1:
            method_name = parts[0]
        else:
            method_name = first_line.split('.')[0] if '.' in first_line else first_line
    
    # Extract the full text parts
    full_block = '\n'.join(lines)
    
    # Find description: text between method name and "Parameters" section
    desc_match = re.search(r'^(.+?)(?=Parameters\s|Return values)', full_block, re.DOTALL)
    if desc_match:
        desc_text = desc_match.group(1).strip()
        # Remove method name from description
        if method_name and desc_text.startswith(method_name):
            desc_text = desc_text[len(method_name):].strip()
        # Remove signature lines (lines with = ... (...))
        sig_match = re.search(r'(\[?[\w\s,\[\]]+\]?\s*=\s*)?\w+\s*\(.*?\)', desc_text)
        if sig_match:
            signature = sig_match.group(0).strip()
            desc_text = desc_text[:sig_match.start()].strip()
        description = desc_text
    
    # Find parameters
    params_match = re.search(r'Parameters\s*\n?(.*?)(?=Return values|Features|$)', full_block, re.DOTALL)
    if params_match:
        params_text = params_match.group(1).strip()
        if params_text.lower() not in ('none.', 'none', ''):
            # Parse parameter lines - typically: paramName followed by description
            param_lines = params_text.split('\n')
            current_param = None
            for line in param_lines:
                line = line.strip()
                if not line:
                    continue
                # Check if this is a parameter name (typically a single word or camelCase)
                if re.match(r'^[a-z][a-zA-Z0-9_]*$', line):
                    if current_param:
                        parameters.append(current_param)
                    current_param = {"name": line, "description": ""}
                elif current_param:
                    current_param["description"] += (" " + line if current_param["description"] else line)
                else:
                    # First parameter might be on same line
                    parts = line.split(None, 1)
                    if len(parts) == 2 and re.match(r'^[a-z]', parts[0]):
                        current_param = {"name": parts[0], "description": parts[1]}
                    else:
                        current_param = {"name": line, "description": ""}
            if current_param:
                parameters.append(current_param)
    
    # Find return values
    return_match = re.search(r'Return values\s*\n?(.*?)(?=Features|$)', full_block, re.DOTALL)
    if return_match:
        ret_text = return_match.group(1).strip()
        if ret_text.lower() not in ('none.', 'none', ''):
            return_values.append(ret_text)
    
    # Find static/const info
    if 'Static: Yes' in full_block:
        is_static = True
    elif 'Static: No' in full_block:
        is_static = False
    
    if 'Const: Yes' in full_block:
        is_const = True
    elif 'Const: No' in full_block:
        is_const = False
    
    return {
        "method_name": method_name,
        "description": description,
        "signature": signature,
        "parameters": parameters,
        "return_values": return_values,
        "is_static": is_static,
        "is_const": is_const,
        "schema": schema,
        "raw_text": block
    }


def generate_markdown(schema, methods):
    """Generate a structured Markdown file for a schema namespace."""
    
    # Clean up schema name for display
    display_schema = schema.replace(':', '.')
    
    lines = []
    lines.append(f"# Adobe Campaign Classic JSAPI — {display_schema}")
    lines.append("")
    lines.append(f"**Schema**: `{schema}`")
    lines.append("")
    lines.append("> **JavaScript Version**: ECMAScript 4 (ES4) ONLY")
    lines.append("> All code examples use `var`, `function(){}`, string concatenation, and indexed for loops.")
    lines.append("> Modern JS features (let, const, arrow functions, template literals, etc.) are NOT supported.")
    lines.append("")
    lines.append("---")
    lines.append("")
    
    # Table of contents
    method_names = [m["method_name"] for m in methods if m.get("method_name") and not m.get("is_intro")]
    if method_names:
        lines.append("## Methods")
        lines.append("")
        for name in method_names:
            anchor = name.lower().replace(" ", "-")
            lines.append(f"- [{name}](#{anchor})")
        lines.append("")
        lines.append("---")
        lines.append("")
    
    # Method entries
    for method in methods:
        if method.get("is_intro"):
            lines.append(method["raw_text"])
            lines.append("")
            continue
        
        name = method.get("method_name", "Unknown")
        lines.append(f"### {name}")
        lines.append("")
        
        if method.get("description"):
            lines.append(method["description"])
            lines.append("")
        
        if method.get("signature"):
            lines.append("**Signature**:")
            lines.append(f"```javascript")
            lines.append(method["signature"])
            lines.append("```")
            lines.append("")
        
        # Parameters table
        if method.get("parameters"):
            lines.append("**Parameters**:")
            lines.append("")
            lines.append("| Parameter | Description |")
            lines.append("|-----------|-------------|")
            for param in method["parameters"]:
                desc = param.get("description", "").replace("|", "\\|").replace("\n", " ")
                lines.append(f"| `{param['name']}` | {desc} |")
            lines.append("")
        else:
            lines.append("**Parameters**: None")
            lines.append("")
        
        # Return values
        if method.get("return_values"):
            lines.append("**Return Values**:")
            lines.append("")
            for rv in method["return_values"]:
                lines.append(f"- {rv}")
            lines.append("")
        else:
            lines.append("**Return Values**: None")
            lines.append("")
        
        # Metadata
        meta_parts = []
        if method.get("is_static") is not None:
            meta_parts.append(f"Static: {'Yes' if method['is_static'] else 'No'}")
        if method.get("is_const") is not None:
            meta_parts.append(f"Const: {'Yes' if method['is_const'] else 'No'}")
        if meta_parts:
            lines.append(f"**Properties**: {' | '.join(meta_parts)}")
            lines.append("")
        
        lines.append("---")
        lines.append("")
    
    return "\n".join(lines)


def schema_to_filename(schema):
    """Convert schema name to a safe filename."""
    # "xtk:queryDef" -> "xtk_queryDef.md"
    return schema.replace(":", "_").replace(" ", "_") + ".md"


def convert_jsapi_pdf():
    """Main conversion function."""
    
    if not os.path.exists(PDF_PATH):
        print(f"ERROR: PDF not found at {PDF_PATH}")
        sys.exit(1)
    
    print(f"Reading PDF: {PDF_PATH}")
    pages = extract_all_text(PDF_PATH)
    print(f"Extracted {len(pages)} pages")
    
    # Combine all pages into one text for parsing
    full_text = "\n".join(pages)
    
    print("Parsing methods and grouping by schema...")
    methods_by_schema = parse_methods(full_text)
    
    print(f"Found {len(methods_by_schema)} schema namespaces:")
    total_methods = 0
    for schema in sorted(methods_by_schema.keys()):
        count = len(methods_by_schema[schema])
        total_methods += count
        print(f"  {schema}: {count} methods")
    print(f"Total: {total_methods} method entries")
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Generate markdown files
    print(f"\nWriting structured Markdown files to: {OUTPUT_DIR}")
    for schema, methods in sorted(methods_by_schema.items()):
        filename = schema_to_filename(schema)
        filepath = os.path.join(OUTPUT_DIR, filename)
        
        md_content = generate_markdown(schema, methods)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(md_content)
        
        print(f"  Created: {filename} ({len(methods)} methods)")
    
    # Also create an index file
    index_path = os.path.join(OUTPUT_DIR, "_index.md")
    with open(index_path, "w", encoding="utf-8") as f:
        f.write("# Adobe Campaign Classic JSAPI Reference Index\n\n")
        f.write("> **JavaScript Version**: ECMAScript 4 (ES4) ONLY\n\n")
        f.write("## Schema Namespaces\n\n")
        f.write("| Schema | Methods | File |\n")
        f.write("|--------|---------|------|\n")
        for schema in sorted(methods_by_schema.keys()):
            count = len(methods_by_schema[schema])
            filename = schema_to_filename(schema)
            f.write(f"| `{schema}` | {count} | [{filename}]({filename}) |\n")
        f.write(f"\n**Total**: {len(methods_by_schema)} schemas, {total_methods} methods\n")
    
    print(f"\nCreated index: _index.md")
    print(f"\nDone! {len(methods_by_schema)} files written to {OUTPUT_DIR}")


if __name__ == "__main__":
    convert_jsapi_pdf()
