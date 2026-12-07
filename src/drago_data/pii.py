"""Stage g: PII scrub (emails, phone numbers incl. Ghana formats, IPs)."""
from __future__ import annotations

import re
from typing import Any

from .schema import Doc

EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b")
# Ghana: +233 24 123 4567 / 00233 24 123 4567 / 024 123 4567 / 0241234567 (mobile 02x/05x, landline 03x)
GH_PHONE = re.compile(r"(?<![\w+])(?:(?:\+|00)233[\s.-]?\(?0?\)?[\s.-]?[2-5]\d[\s.-]?\d{3}[\s.-]?\d{4}|0[2-5]\d[\s.-]?\d{3}[\s.-]?\d{4})(?!\d)")
INTL_PHONE = re.compile(r"(?<![\w+])\+\d{1,3}[\s.-]?\(?\d{1,4}\)?(?:[\s.-]?\d{2,4}){2,4}(?!\d)")
_OCT = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
IPV4 = re.compile(rf"(?<![\d.]){_OCT}(?:\.{_OCT}){{3}}(?![\d]|\.\d)")
IPV6 = re.compile(r"(?<![\w:])(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}(?![\w:])|(?<![\w:])(?:[0-9A-Fa-f]{1,4}:){1,6}(?::[0-9A-Fa-f]{1,4}){1,6}(?![\w:])")


class PIIScrubber:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg or {}
        self.on = bool(self.cfg.get("enabled", True))
        self.ph = self.cfg.get("placeholders", {"email": "<EMAIL>", "phone": "<PHONE>", "ip": "<IP>"})
        self.skip_phone = set(self.cfg.get("phone_skip_sources", []))

    def scrub_text(self, text: str, phone: bool = True) -> tuple[str, dict[str, int]]:
        counts = {"email": 0, "phone": 0, "ip": 0}
        # Cheap necessary conditions first (same results, far fewer regex passes over long web docs): an e-mail needs '@', an IPv6
        # address needs ':', an IPv4 address needs '.'.
        if self.cfg.get("email", True) and "@" in text:
            text, counts["email"] = EMAIL.subn(self.ph["email"], text)
        if phone and self.cfg.get("phone", True):
            text, a = GH_PHONE.subn(self.ph["phone"], text)
            text, b = INTL_PHONE.subn(self.ph["phone"], text)
            counts["phone"] = a + b
        if self.cfg.get("ip", True):
            a = b = 0
            if ":" in text:
                text, a = IPV6.subn(self.ph["ip"], text)
            if "." in text:
                text, b = IPV4.subn(self.ph["ip"], text)
            counts["ip"] = a + b
        return text, counts

    def __call__(self, doc: Doc) -> dict[str, int]:
        if not self.on:
            return {}
        doc.text, counts = self.scrub_text(doc.text, phone=doc.source not in self.skip_phone)
        if any(counts.values()):
            doc.add_tag("pii_scrubbed")
        return counts
