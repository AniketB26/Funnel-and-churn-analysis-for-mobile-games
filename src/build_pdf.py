"""
Builds playgame_report.pdf from markdown using Pandoc.

Run:
    python src/build_pdf.py
"""

import os

# Project root = the folder ABOVE /src
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

REPORT_MD = os.path.join(PROJECT_ROOT, "report", "playgame_report.md")
TEMPLATE = os.path.join(PROJECT_ROOT, "report", "templates", "report_template.tex")
OUTPUT_PDF = os.path.join(PROJECT_ROOT, "report", "playgame_report.pdf")

# Show paths for debugging
print("PROJECT_ROOT:", PROJECT_ROOT)
print("REPORT_MD:", REPORT_MD)
print("TEMPLATE:", TEMPLATE)
print("OUTPUT_PDF:", OUTPUT_PDF)

# Pandoc command
cmd = f"pandoc \"{REPORT_MD}\" --from=markdown --template=\"{TEMPLATE}\" -o \"{OUTPUT_PDF}\" --pdf-engine=pdflatex"

print("\nRunning command:")
print(cmd)

os.system(cmd)

print("\nPDF generated at:", OUTPUT_PDF)
