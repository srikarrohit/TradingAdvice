"""Sends portfolio loss alerts via Gmail SMTP. Requires GMAIL_USER and
GMAIL_APP_PASSWORD env vars (an App Password, not your regular Gmail
password -- Gmail rejects plain SMTP auth. Generate one at
myaccount.google.com/apppasswords, which requires 2FA enabled on the
account). Set these directly on the EC2 box via SSH, not in chat."""
import os
import smtplib
from email.mime.text import MIMEText

from common.utils import get_logger

log = get_logger(__name__)

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 587


def send_email(to_addr: str, subject: str, body: str) -> bool:
    gmail_user = os.environ.get("GMAIL_USER")
    gmail_app_password = os.environ.get("GMAIL_APP_PASSWORD")
    if not gmail_user or not gmail_app_password:
        log.warning("GMAIL_USER/GMAIL_APP_PASSWORD not set -- skipping email alert to %s", to_addr)
        return False
    if not to_addr:
        return False

    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"] = gmail_user
    msg["To"] = to_addr

    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=15) as server:
            server.starttls()
            server.login(gmail_user, gmail_app_password)
            server.sendmail(gmail_user, [to_addr], msg.as_string())
        log.info("Sent alert email to %s: %s", to_addr, subject)
        return True
    except Exception as e:
        log.warning("Failed to send email to %s: %s", to_addr, e)
        return False
