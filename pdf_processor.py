import pymupdf

def extract_text_from_pdf(pdf_path):

    doc = pymupdf.open(pdf_path)

    text = ""

    for page in doc:
        text += page.get_text()

    doc.close()

    return text


pdf_path = "data/sample.pdf"

extracted_text = extract_text_from_pdf(pdf_path)

print(extracted_text)