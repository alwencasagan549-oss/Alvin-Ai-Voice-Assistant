"""Read the newest Gmail headers over IMAP for the wake-up briefing.

The mailbox is opened read-only and every fetch uses ``BODY.PEEK`` so reading
the briefing never marks a message as read. Only the From, Subject, and Date
headers are downloaded -- the message body is never fetched.
"""

from __future__ import annotations

import asyncio
import imaplib
import logging
import re
from dataclasses import dataclass
from email import message_from_bytes
from email.header import decode_header, make_header
from email.utils import parseaddr, parsedate_to_datetime

from .config import settings

log = logging.getLogger("alvin.email")

_WS_RE = re.compile(r"\s+")
_SENSITIVE_RE = re.compile(
    r"\b(?:otp|one[- ]time\s+(?:code|password)|verification\s+code|"
    r"security\s+code|passcode|password\s+reset|two[- ]factor|2fa)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EmailItem:
    """A message header, safe to display and speak.

    ``body`` and ``sender_email`` are populated only when the full message is
    fetched (e.g. for the email-reply intent); header-only briefing fetches
    leave them as empty strings.
    """

    sender: str
    subject: str
    date: str = ""
    unread: bool = True
    body: str = ""
    sender_email: str = ""


def _decode_header_value(value: str | None) -> str:
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value)))
    except (LookupError, UnicodeDecodeError, ValueError):
        return str(value)


def _inline(value: str, limit: int = 120) -> str:
    text = _WS_RE.sub(" ", value or "").strip()
    if len(text) > limit:
        text = text[: max(0, limit - 3)].rstrip() + "..."
    return text


def _display_sender(value: str | None) -> str:
    decoded = _decode_header_value(value)
    name, address = parseaddr(decoded)
    return _inline(name or address, 70)


def _format_date(value: str | None) -> str:
    if not value:
        return ""
    try:
        parsed = parsedate_to_datetime(value)
        return parsed.strftime("%a %H:%M")
    except (TypeError, ValueError, OverflowError):
        return ""


def _is_sensitive(item: EmailItem) -> bool:
    return bool(_SENSITIVE_RE.search(item.subject))


def is_configured() -> bool:
    """True when both the IMAP user and App Password are set."""
    return bool(
        settings.briefing_email_imap_user.strip()
        and settings.briefing_email_imap_password
    )


def _extract_sender_email(from_header: str | None) -> str:
    """Return the bare email address from a From header, or empty string."""
    if not from_header:
        return ""
    try:
        decoded = _decode_header_value(from_header)
        _, address = parseaddr(decoded)
        return address.strip().lower()
    except (LookupError, UnicodeDecodeError, ValueError):
        return ""


def parse_header_bytes(raw: bytes, *, unread: bool = True) -> EmailItem:
    """Turn a fetched header block into an :class:`EmailItem`.

    Exposed separately so the parsing rules can be unit-tested without a live
    IMAP connection.
    """
    message = message_from_bytes(raw)
    from_header = message.get("From")
    return EmailItem(
        sender=_display_sender(from_header),
        subject=_inline(_decode_header_value(message.get("Subject")), 140),
        date=_format_date(message.get("Date")),
        unread=unread,
        sender_email=_extract_sender_email(from_header),
    )


def _extract_plain_body(message) -> str:
    """Extract the best available plain-text body from an email message.

    Prefers text/plain parts over text/html; falls back to the single-part
    body when the message is not multipart. Returns an empty string when no
    usable text body is found.
    """
    if message.is_multipart():
        for part in message.walk():
            content_type = part.get_content_type()
            if content_type == "text/plain":
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    try:
                        return payload.decode(charset, errors="replace")
                    except (LookupError, UnicodeDecodeError):
                        return payload.decode("utf-8", errors="replace")
        # No text/plain part; try text/html as a last resort.
        for part in message.walk():
            if part.get_content_type() == "text/html":
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    try:
                        return payload.decode(charset, errors="replace")
                    except (LookupError, UnicodeDecodeError):
                        return payload.decode("utf-8", errors="replace")
        return ""
    payload = message.get_payload(decode=True)
    if payload:
        charset = message.get_content_charset() or "utf-8"
        try:
            return payload.decode(charset, errors="replace")
        except (LookupError, UnicodeDecodeError):
            return payload.decode("utf-8", errors="replace")
    return ""


def _fetch_full_message_sync(message_id: bytes) -> EmailItem | None:
    """Fetch a single message's full content (RFC822) without marking it read.

    Returns None if the message could not be fetched or parsed.
    """
    host = settings.briefing_email_imap_host
    port = settings.briefing_email_imap_port
    user = settings.briefing_email_imap_user.strip()
    password = settings.briefing_email_imap_password
    folder = settings.briefing_email_folder or "INBOX"

    connection = imaplib.IMAP4_SSL(
        host,
        port,
        timeout=settings.briefing_email_timeout_sec,
    )
    try:
        connection.login(user, password)
        status, _ = connection.select(folder, readonly=True)
        if status != "OK":
            return None

        # BODY.PEEK[] fetches the entire message without setting \Seen.
        status, message_data = connection.fetch(
            message_id, "(BODY.PEEK[])"
        )
        if status != "OK":
            return None

        raw = b"".join(
            part[1]
            for part in (message_data or [])
            if isinstance(part, tuple) and part[1]
        )
        if not raw:
            return None

        message = message_from_bytes(raw)
        from_header = message.get("From")
        subject_header = message.get("Subject")
        date_header = message.get("Date")

        # Check the \Seen flag from the fetch response flags.
        unread = True
        for part in (message_data or []):
            if isinstance(part, tuple) and part[0]:
                flags_str = part[0].decode(errors="replace")
                if "\\Seen" in flags_str:
                    unread = False
                    break

        body = _extract_plain_body(message)
        return EmailItem(
            sender=_display_sender(from_header),
            subject=_inline(_decode_header_value(subject_header), 140),
            date=_format_date(date_header),
            unread=unread,
            body=body,
            sender_email=_extract_sender_email(from_header),
        )
    except Exception:
        log.exception("failed to fetch full email message %s", message_id)
        return None
    finally:
        try:
            connection.logout()
        except (imaplib.IMAP4.error, OSError):
            pass


async def fetch_email_body(message_id: bytes) -> EmailItem | None:
    """Fetch the full content of a single message by IMAP message ID.

    Returns None when email is not configured, the message cannot be fetched,
    or an error occurs. Never marks the message as read (uses BODY.PEEK).
    """
    if not settings.briefing_email_enabled:
        return None
    if not settings.briefing_email_imap_user.strip() or not settings.briefing_email_imap_password:
        return None
    return await asyncio.to_thread(_fetch_full_message_sync, message_id)


async def search_emails_by_name(
    name: str, limit: int = 10
) -> list[EmailItem]:
    """Search the inbox for emails related to a name.

    Matches the name (case-insensitive) against the sender's display name,
    sender's email address, and subject. Returns up to ``limit`` matching
    messages with their full bodies fetched.

    Uses a single IMAP connection: headers are fetched first to match by name,
    then full bodies are fetched only for matched messages -- all on the same
    connection to avoid a second login round-trip.
    """
    if not settings.briefing_email_enabled:
        return []
    if not settings.briefing_email_imap_user.strip() or not settings.briefing_email_imap_password:
        return []

    host = settings.briefing_email_imap_host
    port = settings.briefing_email_imap_port
    user = settings.briefing_email_imap_user.strip()
    password = settings.briefing_email_imap_password
    folder = settings.briefing_email_folder or "INBOX"
    timeout = settings.briefing_email_timeout_sec
    count = max(1, int(limit))

    name_lower = name.strip().lower()
    name_compact = name_lower.replace(" ", "")

    def _search_sync() -> list[EmailItem]:
        import imaplib
        from email import message_from_bytes

        connection = imaplib.IMAP4_SSL(host, port, timeout=timeout)
        try:
            connection.login(user, password)
            status, _ = connection.select(folder, readonly=True)
            if status != "OK":
                return []

            criteria = "UNSEEN" if settings.briefing_email_unread_only else "ALL"
            status, data = connection.search(None, criteria)
            if status != "OK" or not data or not data[0]:
                return []

            message_ids = (data[0] or b"").split()
            unread = settings.briefing_email_unread_only
            if not message_ids and unread:
                status, data = connection.search(None, "ALL")
                if status == "OK":
                    message_ids = (data[0] or b"").split()
                    unread = False

            # Pass 1: fetch headers and match by name.
            matched_ids: list[bytes] = []
            for message_id in reversed(message_ids[-count:]):
                status, message_data = connection.fetch(
                    message_id,
                    "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)])",
                )
                if status != "OK":
                    continue
                raw_parts = []
                for part in (message_data or []):
                    if isinstance(part, tuple) and part[1]:
                        raw_parts.append(part[1])
                    elif isinstance(part, (bytes, bytearray)) and part:
                        raw_parts.append(part)
                raw = b"".join(raw_parts)
                if not raw:
                    continue
                item = parse_header_bytes(raw, unread=unread)
                if settings.briefing_email_skip_sensitive and _is_sensitive(item):
                    continue
                haystack = " ".join(
                    filter(None, [item.sender, item.sender_email, item.subject])
                ).lower()
                email_haystack = (item.sender_email or "").lower()
                email_haystack = email_haystack.replace(".", "").replace("-", "").replace("_", "")
                if name_lower in haystack:
                    matched_ids.append(message_id)
                    continue
                if name_compact:
                    name_email_compact = name_compact.replace(".", "").replace("-", "").replace("_", "")
                    if name_email_compact in email_haystack:
                        matched_ids.append(message_id)

            # Pass 2: fetch full bodies for matched messages on the same connection.
            results: list[EmailItem] = []
            for message_id in matched_ids:
                status, message_data = connection.fetch(message_id, "(BODY.PEEK[])")
                if status != "OK":
                    continue
                raw_parts = []
                for part in (message_data or []):
                    if isinstance(part, tuple) and part[1]:
                        raw_parts.append(part[1])
                    elif isinstance(part, (bytes, bytearray)) and part:
                        raw_parts.append(part)
                raw = b"".join(raw_parts)
                if not raw:
                    continue
                message = message_from_bytes(raw)
                from_header = message.get("From")
                subject_header = message.get("Subject")
                date_header = message.get("Date")
                unread_flag = True
                for part in (message_data or []):
                    if isinstance(part, tuple) and part[0]:
                        flags_str = part[0].decode(errors="replace")
                        if "\\Seen" in flags_str:
                            unread_flag = False
                            break
                body = _extract_plain_body(message)
                results.append(
                    EmailItem(
                        sender=_display_sender(from_header),
                        subject=_inline(_decode_header_value(subject_header), 140),
                        date=_format_date(date_header),
                        unread=unread_flag,
                        body=body,
                        sender_email=_extract_sender_email(from_header),
                    )
                )
            return results
        except Exception:
            log.exception("search_emails_by_name failed")
            return []
        finally:
            try:
                connection.logout()
            except (imaplib.IMAP4.error, OSError):
                pass

    return await asyncio.to_thread(_search_sync)


async def _fetch_email_by_headers(item: EmailItem) -> EmailItem | None:
    """Best-effort: find a message matching the given sender/subject/date and fetch its body.

    Used when fetch_latest_emails returned header-only items and we need the
    full body for a matched email. Searches the inbox for messages whose From
    and Subject match, then fetches the most recent one's full content.
    """
    host = settings.briefing_email_imap_host
    port = settings.briefing_email_imap_port
    user = settings.briefing_email_imap_user.strip()
    password = settings.briefing_email_imap_password
    folder = settings.briefing_email_folder or "INBOX"

    connection = imaplib.IMAP4_SSL(
        host,
        port,
        timeout=settings.briefing_email_timeout_sec,
    )
    try:
        connection.login(user, password)
        status, _ = connection.select(folder, readonly=True)
        if status != "OK":
            return None

        # Search for messages from this sender with this subject.
        criteria = f'(FROM "{item.sender}" SUBJECT "{item.subject}")'
        status, data = connection.search(None, criteria)
        if status != "OK" or not data or not data[0]:
            return None

        message_ids = (data[0] or b"").split()
        if not message_ids:
            return None

        # Fetch the most recent match's full content.
        latest_id = message_ids[-1]
        return await asyncio.to_thread(_fetch_full_message_sync, latest_id)
    except Exception:
        log.exception("failed to find/fetch email matching %r", item.sender)
        return None
    finally:
        try:
            connection.logout()
        except (imaplib.IMAP4.error, OSError):
            pass


def is_smtp_configured() -> bool:
    """True when SMTP user and password are set for sending replies."""
    return bool(
        settings.briefing_email_smtp_user.strip()
        and settings.briefing_email_smtp_password
    )


def _send_email_reply_sync(to_email: str, subject: str, body: str) -> bool:
    """Send an email reply via SMTP. Returns True on success."""
    if not is_smtp_configured():
        log.error("SMTP is not configured; set BRIEFING_EMAIL_SMTP_USER/PASSWORD")
        return False

    from email.message import EmailMessage

    import smtplib

    msg = EmailMessage()
    msg["From"] = settings.briefing_email_smtp_user
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.set_content(body)

    try:
        with smtplib.SMTP(
            settings.briefing_email_smtp_host,
            settings.briefing_email_smtp_port,
            timeout=settings.briefing_email_timeout_sec,
        ) as server:
            server.starttls()
            server.login(
                settings.briefing_email_smtp_user,
                settings.briefing_email_smtp_password,
            )
            server.send_message(msg)
        return True
    except Exception:
        log.exception("failed to send email reply to %s", to_email)
        return False


async def send_email_reply(to_email: str, subject: str, body: str) -> bool:
    """Send an email reply via SMTP (runs in a thread to avoid blocking)."""
    return await asyncio.to_thread(_send_email_reply_sync, to_email, subject, body)


def _fetch_sync(limit: int) -> list[EmailItem]:
    host = settings.briefing_email_imap_host
    port = settings.briefing_email_imap_port
    user = settings.briefing_email_imap_user.strip()
    password = settings.briefing_email_imap_password
    folder = settings.briefing_email_folder or "INBOX"

    connection = imaplib.IMAP4_SSL(
        host,
        port,
        timeout=settings.briefing_email_timeout_sec,
    )
    try:
        connection.login(user, password)
        status, _ = connection.select(folder, readonly=True)
        if status != "OK":
            raise RuntimeError(f"IMAP could not open folder {folder!r}")

        criteria = "UNSEEN" if settings.briefing_email_unread_only else "ALL"
        status, data = connection.search(None, criteria)
        if status != "OK":
            raise RuntimeError("IMAP search failed")

        message_ids = (data[0] or b"").split()
        unread = settings.briefing_email_unread_only
        if not message_ids and unread:
            # No unread mail: fall back to the newest messages so the briefing
            # still reports something useful.
            status, data = connection.search(None, "ALL")
            if status == "OK":
                message_ids = (data[0] or b"").split()
                unread = False

        items: list[EmailItem] = []
        for message_id in reversed(message_ids[-limit:]):
            status, message_data = connection.fetch(
                message_id,
                "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)])",
            )
            if status != "OK":
                continue
            raw = b"".join(
                part[1]
                for part in (message_data or [])
                if isinstance(part, tuple) and part[1]
            )
            if not raw:
                continue
            item = parse_header_bytes(raw, unread=unread)
            if settings.briefing_email_skip_sensitive and _is_sensitive(item):
                log.debug("briefing skipped a sensitive email subject")
                continue
            items.append(item)
        return items
    finally:
        try:
            connection.logout()
        except (imaplib.IMAP4.error, OSError):
            pass


async def fetch_latest_emails(limit: int | None = None) -> list[EmailItem]:
    """Return the newest inbox headers.

    Raises:
        RuntimeError: when IMAP credentials are not configured.
        asyncio.TimeoutError: when IMAP exceeds ``BRIEFING_EMAIL_TIMEOUT_SEC``.
    """
    if not settings.briefing_email_enabled:
        return []
    if not settings.briefing_email_imap_user.strip() or not settings.briefing_email_imap_password:
        raise RuntimeError(
            "Gmail IMAP is not configured; set BRIEFING_EMAIL_IMAP_USER and "
            "BRIEFING_EMAIL_IMAP_PASSWORD (an App Password) in .env"
        )

    count = max(
        1,
        int(limit if limit is not None else settings.briefing_email_count),
    )
    return await asyncio.wait_for(
        asyncio.to_thread(_fetch_sync, count),
        timeout=settings.briefing_email_timeout_sec,
    )
