import os
import re
import fitz  # PyMuPDF
import easyocr
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

def extract_code_from_pdf(pdf_path, output_dir):
    """
    Extracts JavaScript and XML code blocks from a PDF and saves them to text files.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Opening PDF: {pdf_path}")
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        print(f"Error opening PDF: {e}")
        return

    # Patterns to identify code blocks (heuristic based on common keywords)
    # JS often has: var, function, logInfo, xtk:session, foreach
    js_pattern = re.compile(r'(?:\b(?:var|function|logInfo|logWarning|logError|NLWS|xtk:queryDef|xtk:session|document\.write|for|if|else)\b.*?){3,}', re.DOTALL | re.IGNORECASE)
    
    # XML often has <namespace:element attributes="value">
    xml_pattern = re.compile(r'<\??[\w:-]+(\s+[\w:-]+="[^"]*")*\s*\/?>.*?(<\/[\w:-]+>)?', re.DOTALL)
    
    js_count = 0
    xml_count = 0

    print("Extracting text, identifying code blocks, and running OCR on images...")
    full_text = ""
    
    # Initialize OCR reader
    print("Initializing EasyOCR model... (this may take a moment to load weights)")
    try:
        reader = easyocr.Reader(['en'], gpu=True) 
    except Exception as e:
        print(f"Error initializing OCR: {e}. Falling back to CPU...")
        reader = easyocr.Reader(['en'], gpu=False)

    for page_num, page in enumerate(doc, 1):
        # 1) Get native text
        full_text += page.get_text() + "\n"
        
        # 2) Get images on this page
        image_list = page.get_images(full=True)
        if image_list:
            for img_index, img in enumerate(image_list):
                xref = img[0]
                try:
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    
                    # Run OCR directly on image bytes
                    ocr_result = reader.readtext(image_bytes, detail=0)
                    if ocr_result:
                        ocr_string = "\n".join(ocr_result)
                        full_text += f"\n\n--- OCR IMAGE PAGE {page_num} [{img_index}] ---\n"
                        full_text += ocr_string + "\n\n"
                except Exception as e:
                    print(f"Failed OCR on page {page_num} image {img_index}: {e}")
                    
        if page_num % 10 == 0:
            print(f"Processed {page_num}/{len(doc)} pages...")
        
    # Split text into potential blocks based on empty lines or long lines of code
    # We use a slightly more generous split to avoid fragmenting multi-line code blocks
    blocks = re.split(r'\n\s*\n+', full_text)
    
    js_blocks = []
    xml_blocks = []
    
    for block in blocks:
        block = block.strip()
        if not block:
            continue
            
        is_xml = False
        is_js = False
        
        # XML check
        if block.startswith('<') and '>' in block:
             if re.search(r'<\/?[\w:-]+', block):
                 is_xml = True
                 
        # JS check
        # Checking for common JS structural elements
        js_indicators = ['var ', 'vars.', 'function', '()', '{}', 'if (', 'for (', 'logInfo', 'NLWS', 'xtk:', 'nms:']
        indicator_count = sum(1 for ind in js_indicators if ind in block)
        if (indicator_count >= 2 or 'voucherManager' in block or 'vars.' in block) and not is_xml:
             is_js = True

        if is_js:
            js_blocks.append(block)
        elif is_xml:
            xml_blocks.append(block)

    js_count = len(js_blocks)
    xml_count = len(xml_blocks)

    if js_blocks:
        js_filename = os.path.join(output_dir, "extracted_all_codes.js")
        with open(js_filename, 'w', encoding='utf-8') as f:
            for i, b in enumerate(js_blocks, 1):
                f.write(f"// --- EXTRACTED JS BLOCK {i} ---\n")
                f.write(b)
                f.write("\n\n")
                
    if xml_blocks:
        xml_filename = os.path.join(output_dir, "extracted_all_codes.xml")
        with open(xml_filename, 'w', encoding='utf-8') as f:
            for i, b in enumerate(xml_blocks, 1):
                f.write(f"<!-- --- EXTRACTED XML BLOCK {i} --- -->\n")
                f.write(b)
                f.write("\n\n")

    print(f"Extraction complete.")
    print(f"Found and extracted {js_count} JavaScript blocks into a single JS file.")
    print(f"Found and extracted {xml_count} XML blocks into a single XML file.")
    print(f"Saved to: {output_dir}")

if __name__ == "__main__":
    import sys
    
    project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    pdf_path = os.path.join(project_dir, 'documents', 'Samsung CRM 2.0 RunBook_v2.8-combined.pdf')
    output_dir = os.path.join(project_dir, 'documents', 'codes')
    
    # Ensure PyMuPDF is installed
    try:
        import fitz
    except ImportError:
        print("Required library PyMuPDF not found. Installing...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "PyMuPDF"])
        import fitz
        
    if os.path.exists(pdf_path):
        extract_code_from_pdf(pdf_path, output_dir)
    else:
        print(f"PDF not found at: {pdf_path}")
