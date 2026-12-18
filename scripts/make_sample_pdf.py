"""Builds data/sample_documents/travel_expense_policy.pdf (the corpus's PDF sample)."""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parents[1] / "data" / "sample_documents" / "travel_expense_policy.pdf"
PARAS = [
    "Northstar Labs - Travel and Expense Policy (fictional sample document)",
    "Flights. Economy class must be booked for flights shorter than 6 hours. Business class is allowed for flights of 6 hours or longer with director approval.",
    "Hotels. The nightly hotel cap is $220 in standard cities and $320 in high-cost cities such as London, New York and Paris.",
    "Meals. The meal per diem is $75 per day while travelling.",
    "Expense reports. Expense reports must be submitted within 30 days of the trip end date. Receipts are required for every item over $25.",
    "Mileage. Use of a personal car is reimbursed at $0.58 per mile.",
]
styles = getSampleStyleSheet()
story = []
for i, p in enumerate(PARAS):
    story += [Paragraph(p, styles["Title" if i == 0 else "BodyText"]), Spacer(1, 10)]
SimpleDocTemplate(str(OUT), pagesize=A4).build(story)
print("wrote", OUT)
