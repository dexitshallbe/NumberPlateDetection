"""
plate_ocr.py
==========================================================
Wraps EasyOCR to read text off a cropped number-plate image
and normalizes / validates it against the standard Indian
registration plate format, e.g.:

    PB10AB1234   -> Punjab, RTO code 10, series AB, number 1234
    DL1CAB1234   -> Delhi,  RTO code 1,  series CAB, number 1234

EasyOCR often confuses visually similar characters (0/O, 1/I,
8/B, 5/S, 2/Z). We apply a position-aware correction pass
before validating with the regex, since Indian plates have a
predictable letter/digit layout.
==========================================================
"""

import re
import cv2
import easyocr

import config


# ----------------------------------------------------------
# Character-confusion correction tables
# ----------------------------------------------------------
# When a position on the plate MUST be a letter, but OCR
# returned a digit that looks like a letter, swap it back
# (and vice-versa for positions that MUST be digits).
DIGIT_TO_LETTER = {"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z"}
LETTER_TO_DIGIT = {"O": "0", "I": "1", "S": "5", "B": "8", "Z": "2", "Q": "0"}


class PlateOCR:
    def __init__(self):
        self.reader = easyocr.Reader(config.OCR_LANGUAGES, gpu=config.OCR_GPU)

    # ------------------------------------------------------
    # Step 1: Preprocess the cropped plate image for better OCR
    # ------------------------------------------------------
    @staticmethod
    def _preprocess(plate_img):
        """Grayscale + upscale + threshold to make characters crisper."""
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)

        # Upscale small crops -> OCR performs much better on larger text
        h, w = gray.shape
        scale = 2 if max(h, w) < 200 else 1
        if scale > 1:
            gray = cv2.resize(gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    # ------------------------------------------------------
    # Step 2: Run EasyOCR and merge multi-line/multi-box results
    # ------------------------------------------------------
    def _read_raw_text(self, plate_img):
        processed = self._preprocess(plate_img)
        results = self.reader.readtext(processed)

        if not results:
            return "", 0.0

        # Concatenate all detected text fragments left-to-right,
        # weighting overall confidence by the average of all fragments.
        results.sort(key=lambda r: r[0][0][0])  # sort by left x-coordinate
        text = "".join(r[1] for r in results)
        avg_conf = sum(r[2] for r in results) / len(results)

        # Strip anything that isn't alphanumeric
        text = re.sub(r"[^A-Za-z0-9]", "", text).upper()
        return text, avg_conf

    # ------------------------------------------------------
    # Step 3: Position-aware correction against Indian plate layout
    # ------------------------------------------------------
    @staticmethod
    def _correct_indian_format(text):
        """
        Standard layout: LL DD LLL DDDD  (state, RTO code, series, number)
        We don't know the exact split up front (series can be 1-3 letters),
        so we try the most common split (2 letters, 2 digits, 2 letters,
        4 digits) first, then fall back to a looser scan.
        """
        if len(text) < 9 or len(text) > 10:
            return text  # length is already way off; let regex validation reject it

        chars = list(text)

        # Positions 0-1 MUST be letters (state code)
        for i in (0, 1):
            if chars[i] in DIGIT_TO_LETTER:
                chars[i] = DIGIT_TO_LETTER[chars[i]]

        # Positions 2-3 MUST be digits (RTO code)
        for i in (2, 3):
            if chars[i] in LETTER_TO_DIGIT:
                chars[i] = LETTER_TO_DIGIT[chars[i]]

        # Last 4 positions MUST be digits (unique number)
        for i in range(len(chars) - 4, len(chars)):
            if chars[i] in LETTER_TO_DIGIT:
                chars[i] = LETTER_TO_DIGIT[chars[i]]

        # Middle positions (series letters) MUST be letters
        for i in range(4, len(chars) - 4):
            if chars[i] in DIGIT_TO_LETTER:
                chars[i] = DIGIT_TO_LETTER[chars[i]]

        return "".join(chars)

    # ------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------
    def read_plate(self, plate_img):
        """
        Returns:
            (plate_text, confidence) if a valid Indian plate string was
            read with acceptable confidence, otherwise (None, 0.0).
        """
        raw_text, conf = self._read_raw_text(plate_img)
        if not raw_text or conf < config.OCR_MIN_TEXT_CONF:
            return None, 0.0

        corrected = self._correct_indian_format(raw_text)

        if re.match(config.INDIAN_PLATE_REGEX, corrected):
            return corrected, conf

        # Fall back: accept the raw (uncorrected) text if IT matches instead
        if re.match(config.INDIAN_PLATE_REGEX, raw_text):
            return raw_text, conf

        return None, 0.0  # didn't match expected Indian plate format
