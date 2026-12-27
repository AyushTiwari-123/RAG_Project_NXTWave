"""Run six Gemini-enabled checks for manual answer and citation review."""
import json
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
CASES = [
    {
        "category": "Fixed deposits and wealth",
        "question": "What is the minimum fixed deposit amount?",
        "expected_source": "sample_1.pdf",
        "expected_section": "Fixed Deposit Tenures, Interest Rates, and Senior Citizen Advantage",
        "check_for": ["₹1,000"],
    },
    {
        "category": "UPI and payments",
        "question": "What should I do if a UPI transaction is debited but the receiver did not get it?",
        "expected_source": "sample_2.pdf",
        "expected_section": "Failed Transactions and Auto-Reversal Turnaround Time",
        "check_for": ["automatically reversed", "T+2 business days"],
    },
    {
        "category": "Credit cards",
        "question": "What cashback does the Neo credit card provide?",
        "expected_source": "sample_3.pdf",
        "expected_section": "FinBase Neo Credit Card",
        "check_for": ["1.0%", "eligible retail POS", "online e-commerce"],
    },
    {
        "category": "Savings accounts",
        "question": "What interest rate does the savings account pay?",
        "expected_source": "sample_4.pdf",
        "expected_section": "Tiered Savings Account Interest Rate Slabs",
        "check_for": ["3.50%", "6.00%", "7.00%", "credited quarterly"],
    },
    {
        "category": "Personal loans",
        "question": "What is the personal loan processing fee?",
        "expected_source": "sample_5.pdf",
        "expected_section": "Interest Rate Mechanics & Processing Fees",
        "check_for": ["1.5%", "₹1,000", "₹15,000", "18%"],
    },
    {
        "category": "KYC and security",
        "question": "What are the requirements for Video KYC?",
        "expected_source": "sample_6.pdf",
        "expected_section": "Video KYC Process, Timings, and Prerequisites",
        "check_for": ["original physical PAN card", "blank white sheet", "pen", "GPS"],
    },
]


def ask(question):
    payload = json.dumps(
        {"question": question, "history": [], "generate_answer": True}
    ).encode()
    request = Request(
        f"{BASE}/api/ask",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def main():
    results = []
    for case in CASES:
        try:
            response = ask(case["question"])
            results.append(
                {
                    **case,
                    "answer": response.get("answer"),
                    "grounded": response.get("grounded"),
                    "generation_used": response.get("generation_used"),
                    "generation_status": response.get("generation_status"),
                    "sources": [
                        {
                            "name": source.get("name"),
                            "page": source.get("page"),
                            "section": source.get("section"),
                        }
                        for source in response.get("sources", [])
                    ],
                }
            )
        except (HTTPError, URLError, TimeoutError) as error:
            results.append({**case, "request_error": str(error)})
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 1 if any("request_error" in result for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
