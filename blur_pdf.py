
import fitz
import easyocr
import cv2
import numpy as np
import re
import argparse
import os
import sys

# ==========================================
# CONFIGURATION
# ==========================================

ZOOM = 2
SCREEN_WIDTH = 1200
SCREEN_HEIGHT = 750

print("[INFO] Initializing OCR...")
reader = easyocr.Reader(['en'], gpu=False)

PATTERNS = {
    "EMAIL": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',

    "PHONE": r'(?<!\d)(?:\+91[\s.-]?)?[6-9]\d{9}(?!\d)',

    "AADHAAR": r'(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)',

    "PAN": r'\b[A-Z]{5}\d{4}[A-Z]\b'
}


# ==========================================
# DETECT SENSITIVE INFORMATION
# ==========================================

def detect_sensitive(text, custom_terms):

    for category, pattern in PATTERNS.items():

        if re.search(pattern, text, re.IGNORECASE):
            return category

    for term in custom_terms:

        if term.lower() in text.lower():
            return "CUSTOM"

    return None


# ==========================================
# ADD REDACTION ANNOTATION
# ==========================================

def add_redaction(page, rect, label="REDACTED"):

    # Slightly expand the rectangle to cover
    # surrounding text pixels.

    rect = fitz.Rect(
        rect.x0 - 1,
        rect.y0 - 1,
        rect.x1 + 1,
        rect.y1 + 1
    )

    rect = rect & page.rect

    if rect.is_empty:
        return False

    page.add_redact_annot(
        rect,
        text=f"[{label}]",
        fill=(0, 0, 0),
        text_color=(1, 1, 1),
        fontsize=6
    )

    return True


# ==========================================
# PROCESS SEARCHABLE PDF
# ==========================================

def process_text_pdf(page, custom_terms):

    text = page.get_text()
    count = 0

    for category, pattern in PATTERNS.items():

        matches = re.finditer(
            pattern,
            text,
            re.IGNORECASE
        )

        for match in matches:

            matched_text = match.group()

            rects = page.search_for(matched_text)

            for rect in rects:

                if add_redaction(page, rect, category):
                    print(f"[DETECTED] {category}: {matched_text}")
                    count += 1

    # Custom terms
    for term in custom_terms:

        for rect in page.search_for(term):

            if add_redaction(page, rect, "REDACTED"):
                print(f"[DETECTED] CUSTOM: {term}")
                count += 1

    return count


# ==========================================
# PROCESS SCANNED PDF USING OCR
# ==========================================

def process_scanned_pdf(page, custom_terms):

    pix = page.get_pixmap(
        matrix=fitz.Matrix(ZOOM, ZOOM),
        alpha=False
    )

    image = np.frombuffer(
        pix.samples,
        dtype=np.uint8
    ).reshape(
        pix.height,
        pix.width,
        3
    )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    results = reader.readtext(image)

    count = 0

    for box, text, confidence in results:

        if confidence < 0.30:
            continue

        category = detect_sensitive(
            text,
            custom_terms
        )

        if not category:
            continue

        points = np.array(box)

        x1 = points[:, 0].min() / ZOOM
        y1 = points[:, 1].min() / ZOOM
        x2 = points[:, 0].max() / ZOOM
        y2 = points[:, 1].max() / ZOOM

        rect = fitz.Rect(x1, y1, x2, y2)

        if add_redaction(page, rect, category):
            print(f"[OCR DETECTED] {category}: {text}")
            count += 1

    return count


# ==========================================
# RENDER PDF PAGE FOR MANUAL SELECTION
# ==========================================

def render_page(page):

    pix = page.get_pixmap(
        matrix=fitz.Matrix(ZOOM, ZOOM),
        alpha=False
    )

    image = np.frombuffer(
        pix.samples,
        dtype=np.uint8
    ).reshape(
        pix.height,
        pix.width,
        3
    )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    # Calculate resize ratio
    height, width = image.shape[:2]

    scale = min(
        SCREEN_WIDTH / width,
        SCREEN_HEIGHT / height,
        1.0
    )

    display = cv2.resize(
        image,
        (
            max(1, int(width * scale)),
            max(1, int(height * scale))
        )
    )

    return display


# ==========================================
# MANUAL SIGNATURE / STAMP SELECTION
# ==========================================

def manual_signature_selection(doc):

    total_pages = len(doc)
    page_number = 0
    count = 0

    window = "PDF PERSONAL INFORMATION REDACTOR"

    cv2.namedWindow(
        window,
        cv2.WINDOW_NORMAL
    )

    print("\n========== MANUAL SELECTION ==========")
    print("N     : Next page")
    print("P     : Previous page")
    print("M     : Select signature/stamp")
    print("S     : Skip current page")
    print("ESC   : Finish selection")
    print("======================================")

    while 0 <= page_number < total_pages:

        page = doc[page_number]

        display = render_page(page)

        # Add navigation instructions
        preview = display.copy()

        cv2.putText(
            preview,
            f"PAGE {page_number + 1}/{total_pages}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        cv2.putText(
            preview,
            "N: Next | P: Previous | M: Select | S: Skip | ESC: Finish",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

        cv2.imshow(window, preview)

        key = cv2.waitKey(0) & 0xFF

        # NEXT PAGE
        if key == ord('n'):

            page_number = min(
                page_number + 1,
                total_pages - 1
            )

        # PREVIOUS PAGE
        elif key == ord('p'):

            page_number = max(
                page_number - 1,
                0
            )

        # SKIP PAGE
        elif key == ord('s'):

            page_number += 1

        # SELECT SIGNATURE
        elif key == ord('m'):

            cv2.destroyWindow(window)

            display = render_page(page)

            print(
                f"\n[SELECT] Page {page_number + 1}"
            )

            print("Drag rectangle around signature.")
            print("Press ENTER to confirm.")
            print("Press C to cancel.")

            x, y, w, h = cv2.selectROI(
                "Select Signature / Stamp",
                display,
                showCrosshair=True,
                fromCenter=False
            )

            cv2.destroyAllWindows()

            if w > 0 and h > 0:

                # Calculate actual PDF coordinate scale
                scale_x = display.shape[1] / page.rect.width
                scale_y = display.shape[0] / page.rect.height

                rect = fitz.Rect(
                    x / scale_x,
                    y / scale_y,
                    (x + w) / scale_x,
                    (y + h) / scale_y
                )

                if add_redaction(
                    page,
                    rect,
                    "SIGNATURE"
                ):
                    count += 1

                    print(
                        "[SUCCESS] Signature area selected."
                    )

            else:

                print("[INFO] Selection cancelled.")

            cv2.namedWindow(
                window,
                cv2.WINDOW_NORMAL
            )

        # FINISH
        elif key == 27:

            break

        else:

            print("[INFO] Invalid key.")

    cv2.destroyAllWindows()

    print(
        f"\n[INFO] Manual redactions selected: {count}"
    )

    return count


# ==========================================
# MAIN PDF PROCESSING
# ==========================================

def process_pdf(
    input_path,
    output_path,
    custom_terms,
    manual_signature
):

    if not os.path.isfile(input_path):

        print("[ERROR] Input PDF not found.")
        return

    if os.path.abspath(input_path) == os.path.abspath(output_path):

        print("[ERROR] Input and output must be different.")
        return

    if not input_path.lower().endswith(".pdf"):

        print("[ERROR] Input must be a PDF.")
        return

    doc = fitz.open(input_path)

    if doc.is_encrypted:

        print("[ERROR] PDF is encrypted/password protected.")
        doc.close()
        return

    total = 0

    try:

        # STEP 1: Automatic detection
        for page_number, page in enumerate(doc):

            print("\n" + "=" * 45)
            print(f"PROCESSING PAGE {page_number + 1}")
            print("=" * 45)

            extracted_text = page.get_text().strip()

            if extracted_text:

                print("[INFO] Searchable PDF detected.")

                count = process_text_pdf(
                    page,
                    custom_terms
                )

            else:

                print("[INFO] Scanned PDF detected.")

                count = process_scanned_pdf(
                    page,
                    custom_terms
                )

            total += count

            print(
                f"[INFO] Automatic redactions: {count}"
            )

        # STEP 2: Manual signature selection
        if manual_signature:

            manual_count = manual_signature_selection(doc)

            total += manual_count

        # STEP 3: Apply all redactions
        print("\n[INFO] Applying permanent redactions...")

        for page_number, page in enumerate(doc):

            if page.annots() is not None:

                page.apply_redactions()

            print(
                f"[INFO] Finalized page {page_number + 1}"
            )

        # STEP 4: Save output
        doc.save(
            output_path,
            garbage=4,
            deflate=True
        )

        print("\n" + "=" * 45)
        print("PROCESSING COMPLETED")
        print("=" * 45)

        print(f"Total redactions: {total}")
        print(f"Output PDF: {output_path}")

    finally:

        doc.close()


# ==========================================
# COMMAND LINE INTERFACE
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="PDF Personal Information Redaction Tool"
    )

    parser.add_argument(
        "input",
        help="Input PDF file"
    )

    parser.add_argument(
        "output",
        help="Output PDF file"
    )

    parser.add_argument(
        "--redact",
        nargs="*",
        default=[],
        help="Custom words to redact"
    )

    parser.add_argument(
        "--manual-signature",
        action="store_true",
        help="Enable manual signature selection"
    )

    args = parser.parse_args()

    try:

        process_pdf(
            args.input,
            args.output,
            args.redact,
            args.manual_signature
        )

    except Exception as error:

        print(f"\n[ERROR] {error}")
        sys.exit(1)
