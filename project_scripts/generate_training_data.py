"""
Generate Q&A training data from structured JSAPI Markdown files.

Reads the structured Markdown files and generates question-answer pairs
in JSONL format suitable for LoRA fine-tuning.

Usage:
    python scripts/generate_training_data.py

Output:
    training_data/jsapi_training.jsonl
"""

import os
import re
import json
import random

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
STRUCTURED_DIR = os.path.join(PROJECT_DIR, "documents", "structured")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "training_data")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "jsapi_training.jsonl")

# System prompt for all training examples
SYSTEM_PROMPT = """You are an Adobe Campaign Classic expert. You ONLY use ECMAScript 4 (ES4) JavaScript.
NEVER use modern JavaScript features: no let/const, no arrow functions, no template literals, no destructuring, no async/await, no ES6+ array methods.
Always use: var for variables, function(){} for functions, string concatenation with +, indexed for loops.
Only use Adobe Campaign Classic JSAPI functions documented in the official documentation."""


def parse_markdown_methods(filepath):
    """Parse a structured markdown file and extract method info."""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    
    # Extract schema name
    schema_match = re.search(r'\*\*Schema\*\*:\s*`([^`]+)`', content)
    schema = schema_match.group(1) if schema_match else "unknown"
    
    methods = []
    
    # Split by ### headers (method entries)
    method_blocks = re.split(r'^### ', content, flags=re.MULTILINE)
    
    for block in method_blocks[1:]:  # Skip first (preamble)
        lines = block.strip().split('\n')
        if not lines:
            continue
        
        method_name = lines[0].strip()
        
        # Skip page number artifacts
        if method_name.startswith("Page "):
            continue
        
        # Extract signature
        sig_match = re.search(r'```javascript\n(.*?)\n```', block, re.DOTALL)
        signature = sig_match.group(1).strip() if sig_match else ""
        
        # Extract description (text between header and first **)
        desc_lines = []
        for line in lines[1:]:
            if line.startswith("**") or line.startswith("```"):
                break
            if line.strip():
                desc_lines.append(line.strip())
        description = " ".join(desc_lines)
        
        # Extract parameters
        params = []
        params_match = re.search(r'\*\*Parameters\*\*:\s*\n\n\|.*?\n\|.*?\n(.*?)(?=\n\*\*|\n---|\Z)', block, re.DOTALL)
        if params_match:
            for row in params_match.group(1).strip().split('\n'):
                row = row.strip()
                if row.startswith('|') and not row.startswith('|---'):
                    cells = [c.strip() for c in row.split('|')[1:-1]]
                    if len(cells) >= 2:
                        params.append({"name": cells[0].strip('`'), "desc": cells[1]})
        
        # Extract return values
        return_match = re.search(r'\*\*Return Values\*\*:\s*\n\n- (.*?)(?=\n\*\*|\n---|\Z)', block, re.DOTALL)
        return_val = return_match.group(1).strip() if return_match else "None"
        
        # Extract static/const
        is_static = "Static: Yes" in block
        
        methods.append({
            "name": method_name,
            "schema": schema,
            "description": description,
            "signature": signature,
            "parameters": params,
            "return_value": return_val,
            "is_static": is_static,
            "raw_block": block[:500]  # Limited raw text for context
        })
    
    return methods


def generate_qa_pairs(methods):
    """Generate diverse Q&A training pairs from parsed methods."""
    qa_pairs = []
    
    for method in methods:
        schema = method["schema"]
        name = method["name"]
        sig = method["signature"]
        desc = method["description"]
        params = method["parameters"]
        ret_val = method["return_value"]
        is_static = method["is_static"]
        
        if not name or name.startswith("Page "):
            continue
        
        schema_display = schema.replace(":", ".")
        
        # --- Type 1: What does this method do? ---
        if desc:
            qa_pairs.append({
                "instruction": f"What does the {name} method do in Adobe Campaign Classic ({schema})?",
                "output": f"The {name} method in the {schema_display} schema {desc}\n\nSchema: {schema}\nStatic: {'Yes' if is_static else 'No'}"
            })
        
        # --- Type 2: How to use / call this method ---
        if sig:
            usage_answer = f"To use the {name} method from the {schema_display} schema in Adobe Campaign Classic:\n\n```javascript\n"
            if is_static:
                # Static methods are called differently
                usage_answer += f"// Static method call\nvar result = {sig};\n"
            else:
                usage_answer += f"// Instance method call\n{sig};\n"
            usage_answer += "```\n"
            
            if params:
                usage_answer += "\nParameters:\n"
                for p in params:
                    usage_answer += f"- {p['name']}: {p['desc']}\n"
            
            if ret_val and ret_val != "None":
                usage_answer += f"\nReturns: {ret_val}\n"
            
            usage_answer += "\nIMPORTANT: Use only ES4 syntax (var, function(){}, string concatenation with +, indexed for loops)."
            
            qa_pairs.append({
                "instruction": f"How do I use the {name} method in Adobe Campaign Classic?",
                "output": usage_answer
            })
        
        # --- Type 3: What parameters does it accept? ---
        if params:
            params_answer = f"The {name} method ({schema_display}) accepts the following parameters:\n\n"
            for p in params:
                params_answer += f"- **{p['name']}**: {p['desc']}\n"
            if ret_val and ret_val != "None":
                params_answer += f"\nReturn value: {ret_val}"
            
            qa_pairs.append({
                "instruction": f"What parameters does the {name} method accept in Adobe Campaign ({schema})?",
                "output": params_answer
            })
        
        # --- Type 4: Write code example ---
        if sig and params:
            code_answer = f"Here is an ES4-compatible code example for calling {name} in Adobe Campaign Classic:\n\n```javascript\n"
            code_answer += f"// Using {schema_display}.{name}\n"
            
            # Build example variable declarations
            for p in params:
                pname = p['name'].replace('`', '')
                code_answer += f'var {pname} = ""; // {p["desc"]}\n'
            
            code_answer += f"\n// Call the method\nvar result = {sig};\n"
            
            if ret_val and ret_val != "None":
                code_answer += f'\nlogInfo("Result: " + result);\n'
            
            code_answer += "```\n"
            code_answer += "\nNote: All code uses ES4 syntax only (var, function declarations, string concatenation with +)."
            
            qa_pairs.append({
                "instruction": f"Write an ES4-compatible JavaScript example for {schema_display}.{name} in Adobe Campaign Classic.",
                "output": code_answer
            })
    
    return qa_pairs


def generate_general_es4_pairs():
    """Generate general ES4 vs modern JS training pairs."""
    pairs = []
    
    # ES4 constraint awareness
    es4_examples = [
        {
            "instruction": "Write JavaScript to declare variables in Adobe Campaign Classic.",
            "output": "In Adobe Campaign Classic, you must use `var` for all variable declarations. The `let` and `const` keywords are NOT supported.\n\n```javascript\n// CORRECT - ES4 syntax\nvar recipientName = \"John\";\nvar recipientId = 12345;\nvar isActive = true;\n\n// WRONG - Modern JS (NOT supported)\n// let recipientName = \"John\";\n// const recipientId = 12345;\n```"
        },
        {
            "instruction": "How to write a loop in Adobe Campaign Classic JavaScript?",
            "output": "In Adobe Campaign Classic (ES4), you must use standard indexed `for` loops. `for...of`, `for...in`, and `Array.forEach()` are NOT supported.\n\n```javascript\n// CORRECT - ES4 indexed for loop\nvar items = [\"a\", \"b\", \"c\"];\nfor (var i = 0; i < items.length; i++) {\n    logInfo(\"Item: \" + items[i]);\n}\n\n// WRONG - Modern JS (NOT supported)\n// for (let item of items) { ... }\n// items.forEach(item => { ... });\n// items.forEach(function(item) { ... }); // forEach not available\n```"
        },
        {
            "instruction": "How to concatenate strings in Adobe Campaign Classic?",
            "output": "In Adobe Campaign Classic (ES4), you must use the `+` operator for string concatenation. Template literals (backticks) are NOT supported.\n\n```javascript\n// CORRECT - ES4 string concatenation\nvar firstName = \"John\";\nvar lastName = \"Doe\";\nvar fullName = firstName + \" \" + lastName;\nlogInfo(\"Full name: \" + fullName);\n\n// WRONG - Template literals (NOT supported)\n// var fullName = `${firstName} ${lastName}`;\n```"
        },
        {
            "instruction": "How to define a function in Adobe Campaign Classic JavaScript?",
            "output": "In Adobe Campaign Classic (ES4), you must use the `function` keyword. Arrow functions (`=>`) are NOT supported.\n\n```javascript\n// CORRECT - ES4 function declaration\nfunction processRecipient(recipientId) {\n    var query = xtk.queryDef.create(\n        <queryDef schema=\"nms:recipient\" operation=\"get\">\n            <select>\n                <node expr=\"@firstName\"/>\n                <node expr=\"@lastName\"/>\n                <node expr=\"@email\"/>\n            </select>\n            <where>\n                <condition expr={\"@id = \" + recipientId}/>\n            </where>\n        </queryDef>\n    );\n    var result = query.ExecuteQuery();\n    return result;\n}\n\n// WRONG - Arrow functions (NOT supported)\n// var processRecipient = (id) => { ... };\n```"
        },
        {
            "instruction": "How to query recipients in Adobe Campaign Classic?",
            "output": "To query recipients in Adobe Campaign Classic, use `xtk.queryDef.create()` with ES4 syntax:\n\n```javascript\n// Query all active recipients\nvar query = xtk.queryDef.create(\n    <queryDef schema=\"nms:recipient\" operation=\"select\">\n        <select>\n            <node expr=\"@id\"/>\n            <node expr=\"@firstName\"/>\n            <node expr=\"@lastName\"/>\n            <node expr=\"@email\"/>\n        </select>\n        <where>\n            <condition expr=\"@isActive = 1\"/>\n        </where>\n    </queryDef>\n);\n\nvar result = query.ExecuteQuery();\n\n// Loop through results using ES4 for-each\nfor each (var recipient in result.recipient) {\n    logInfo(\"Recipient: \" + recipient.@firstName + \" \" + recipient.@lastName);\n}\n```\n\nNote: Use `for each` (E4X syntax) to iterate over XML results. Standard `for(var i=0; ...)` also works."
        },
        {
            "instruction": "How to use NLWS to query data in Adobe Campaign Classic?",
            "output": "NLWS (Neolane Web Services) provides an alternative way to query data in Adobe Campaign Classic:\n\n```javascript\n// Using NLWS.xtkQueryDef to select workflows\nvar query = NLWS.xtkQueryDef.create(\n    {queryDef: {\n        schema: \"xtk:workflow\",\n        operation: \"select\",\n        select: {\n            node: [{expr: \"@id\"}, {expr: \"@internalName\"}, {expr: \"@label\"}]\n        },\n        where: {\n            condition: [{expr: \"@state = 1\"}]\n        }\n    }}\n);\n\nvar result = query.ExecuteQuery();\nlogInfo(\"Found workflows: \" + result.getElements().length);\n```\n\nNote: All code uses ES4 syntax with `var` declarations and string concatenation."
        },
        {
            "instruction": "How to handle errors in Adobe Campaign Classic JavaScript?",
            "output": "In Adobe Campaign Classic (ES4), use try/catch for error handling:\n\n```javascript\ntry {\n    var query = xtk.queryDef.create(\n        <queryDef schema=\"nms:recipient\" operation=\"get\">\n            <select>\n                <node expr=\"@email\"/>\n            </select>\n            <where>\n                <condition expr=\"@id = 12345\"/>\n            </where>\n        </queryDef>\n    );\n    var result = query.ExecuteQuery();\n    logInfo(\"Email: \" + result.@email);\n} catch (e) {\n    logWarning(\"Error occurred: \" + e.message);\n}\n```\n\nNote: Use `logInfo()`, `logWarning()`, and `logError()` for logging. Do NOT use `console.log()` (not available in Adobe Campaign)."
        },
        {
            "instruction": "How to load a JavaScript library in Adobe Campaign Classic?",
            "output": "In Adobe Campaign Classic, use `loadLibrary()` to import shared JavaScript function libraries:\n\n```javascript\n// Load the common utility library\nloadLibrary(\"xtk:common.js\");\n\n// Now you can use functions from the library\nvar isoDate = Format.toISO8601(new Date());\nlogInfo(\"Current date in ISO format: \" + isoDate);\n```\n\nFor JSSP pages, use the page directive instead:\n```javascript\n<%@ page import=\"xtk:common.js\" %>\n```\n\nNote: `loadLibrary()` cannot be used in email personalization scripts."
        },
        {
            "instruction": "How to create and manipulate XML in Adobe Campaign Classic?",
            "output": "Adobe Campaign Classic uses E4X (ECMAScript for XML) for native XML manipulation:\n\n```javascript\n// Create XML using E4X literal syntax\nvar myXml = <root>\n    <item id=\"1\"/>\n    <item id=\"2\">content here</item>\n</root>;\n\n// Access attributes\nvar id = myXml.item[0].@id; // \"1\"\n\n// Dynamic substitution\nvar tagName = \"delivery\";\nvar myDoc = <{tagName} id=\"42\">Hello</{tagName}>;\n\n// Access child elements\nvar name = myXml.name(); // returns element name\nvar parent = myXml.parent(); // returns parent or null\n\n// Check if attribute exists\nif (myXml.attribute('id').length() == 0) {\n    logInfo(\"No id attribute\");\n}\n\n// Enumerate child elements\nfor each (var item in myXml.item) {\n    logInfo(\"Item id: \" + item.@id);\n}\n```"
        },
        {
            "instruction": "How to work with dates in Adobe Campaign Classic JavaScript?",
            "output": "In Adobe Campaign Classic (ES4), dates use standard JavaScript Date objects plus JSAPI utilities:\n\n```javascript\n// Load the common library for date utilities\nloadLibrary(\"xtk:common.js\");\n\n// Get current date\nvar now = new Date();\n\n// Convert to ISO8601 format (required for XML/queries)\nvar isoDate = Format.toISO8601(now);\n\n// Use in a query with date condition\nvar query = xtk.queryDef.create(\n    <queryDef schema=\"nms:delivery\" operation=\"select\">\n        <select>\n            <node expr=\"@id\"/>\n            <node expr=\"@label\"/>\n        </select>\n        <where>\n            <condition expr={\"@lastModified > #\" + isoDate + \"#\"}/>\n        </where>\n    </queryDef>\n);\n\nvar result = query.ExecuteQuery();\nlogInfo(\"Deliveries modified after \" + isoDate + \": \" + result.getElements().length);\n```\n\nNote: Date literals in queries must be wrapped with `#` characters in ISO8601 format."
        }
    ]
    
    pairs.extend(es4_examples)
    return pairs


def main():
    if not os.path.exists(STRUCTURED_DIR):
        print(f"ERROR: Structured docs not found at {STRUCTURED_DIR}")
        print("Run convert_jsapi.py first to create structured Markdown files.")
        return
    
    print(f"Reading structured Markdown files from: {STRUCTURED_DIR}")
    
    all_methods = []
    md_files = [f for f in os.listdir(STRUCTURED_DIR) if f.endswith('.md') and f != '_index.md']
    
    for md_file in sorted(md_files):
        filepath = os.path.join(STRUCTURED_DIR, md_file)
        methods = parse_markdown_methods(filepath)
        all_methods.extend(methods)
        print(f"  Parsed: {md_file} ({len(methods)} methods)")
    
    print(f"\nTotal methods parsed: {len(all_methods)}")
    
    # Generate Q&A pairs from methods
    print("Generating Q&A pairs from method documentation...")
    qa_pairs = generate_qa_pairs(all_methods)
    
    # Add general ES4 pairs
    print("Adding general ES4/JSAPI training pairs...")
    general_pairs = generate_general_es4_pairs()
    qa_pairs.extend(general_pairs)
    
    # Shuffle for better training
    random.seed(42)
    random.shuffle(qa_pairs)
    
    # Write to JSONL in ChatML/Alpaca format
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for pair in qa_pairs:
            entry = {
                "instruction": pair["instruction"],
                "input": "",
                "output": pair["output"],
                "system": SYSTEM_PROMPT
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    
    print(f"\nGenerated {len(qa_pairs)} training pairs")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Format: JSONL (Alpaca-style with system prompt)")
    
    # Print some stats
    method_qa = len(qa_pairs) - len(general_pairs)
    print(f"\nBreakdown:")
    print(f"  Method-specific Q&A: {method_qa}")
    print(f"  General ES4/JSAPI Q&A: {len(general_pairs)}")


if __name__ == "__main__":
    main()
