"""Dataset-only design and legal-status metadata for Indian notes."""

from collections import Counter
from typing import Literal

Series = Literal["modern", "older", "unknown"]
LegalTender = Literal["legal_tender", "demonetised", "unknown"]
Circulation = Literal["withdrawn", "unknown"]
Side = Literal["front", "back", "unknown"]
FIELDS = ("series", "legal_tender", "circulation", "side")

# Publisher folders are hints. The INDIA20 folder has no series in its name.
MODERN_FOLDERS = {"INDIA10NEW", "INDIA50NEW", "INDIA100NEW", "INDIA200", "INDIA500", "INDIA2000"}
OLDER_FOLDERS = {"INDIA10OLD", "INDIA50OLD", "INDIA100OLD"}
PRIORITY = ("20", "200", "500", "10", "100", "50", "2000")
REFERENCE = "https://indiancurrency.rbi.org.in/"
RBI_2000 = "https://www.rbi.org.in/scripts/FS_Notification.aspx?Id=13476"
RBI_FAQ = "https://rbi.org.in/commonman/English/Scripts/FAQs.aspx?Id=3158"
MODERN_DESIGNS = {
    "10": "Chocolate brown · Konark Sun Temple",
    "20": "Greenish-yellow · Ellora Caves",
    "50": "Fluorescent blue · Hampi chariot",
    "100": "Lavender · Rani ki Vav",
    "200": "Bright yellow · Sanchi Stupa",
    "500": "Stone grey · Red Fort",
    "2000": "Magenta · Mangalyaan",
}


def design_hint(category):
    if category in MODERN_FOLDERS:
        return "modern"
    if category in OLDER_FOLDERS:
        return "older"
    return "unknown"


def valid_positive(label, metadata):
    """Conservative eligibility for a newly reviewed INR image."""
    return (label in MODERN_DESIGNS and metadata.get("series") in {"modern", "older"}
            and metadata.get("legal_tender") == "legal_tender"
            and not (label == "500" and metadata["series"] == "older")
            and not (label in {"200", "2000"} and metadata["series"] == "older"))


def annotate(item, decision):
    values = {field: (decision or {}).get(field, "unknown") for field in FIELDS}
    values["series_hint"] = item.get("series_hint", design_hint(item["category"]))
    observed = item.get("observed_series", "unknown")
    values["confirmed_series"] = values["series"] if values["series"] != "unknown" else observed
    confirmed = values["confirmed_series"]
    hint = values["series_hint"]
    values["design_evidence"] = (f"confirmed_{confirmed}" if confirmed != "unknown" else
                                 f"suspected_{hint}" if hint != "unknown" else "unknown")
    return values


def coverage(rows):
    """Count review outcomes and observed metadata without counting hints as confirmation."""
    dimensions = ("label", "series", "series_hint", "design_evidence", "side", "source", "legal_tender", "circulation")
    groups = {name: {} for name in dimensions}
    totals = Counter()
    verified = set()
    for row in rows:
        status = row["coverage_status"]
        totals[status] += 1
        if row.get("verified_physical_id"):
            verified.add(row["verified_physical_id"])
        for name in dimensions:
            counts = groups[name].setdefault(row.get(name, "unknown"), Counter())
            counts[status] += 1
    return {"totals": dict(totals), "verified_physical_groups": len(verified), "by": groups}


def order_modern(items, accepted):
    """Rank observed/publisher modern candidates first, then unknown and older."""
    return sorted(range(len(items)), key=lambda index: (
        {"confirmed_modern": 0, "suspected_modern": 1, "unknown": 2,
         "confirmed_older": 3, "suspected_older": 3}[items[index]["design_evidence"]],
        accepted.get(items[index]["label"], 0),
        PRIORITY.index(items[index]["label"]),
        index,
    ))
