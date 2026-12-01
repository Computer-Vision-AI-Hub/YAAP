"""Main's self-signed certificate for the members' port. Made once; members compare its fingerprint
with the one main reads out before they accept their browser's warning."""
from __future__ import annotations

import datetime as dt
import hashlib
import ipaddress
import os

from ...config import DATA_DIR
from ...db import TeamSettings

TEAM_DIR = DATA_DIR / "team"


def _fingerprint(der: bytes) -> str:
    h = hashlib.sha256(der).hexdigest().upper()
    return ":".join(h[i:i + 2] for i in range(0, len(h), 2))


def generate(addrs: list[str]) -> tuple[str, str, str]:
    """→ (certificate PEM, private key PEM, SHA-256 fingerprint as browsers show it)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "YAAP team session")])
    alt = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    for a in addrs:
        try:
            alt.append(x509.IPAddress(ipaddress.ip_address(a)))
        except ValueError:
            alt.append(x509.DNSName(a))
    start = dt.datetime.utcnow() - dt.timedelta(days=1)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(start)
            .not_valid_after(start + dt.timedelta(days=5 * 365))
            .add_extension(x509.SubjectAlternativeName(alt), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .sign(key, hashes.SHA256()))
    cert_pem = cert.public_bytes(serialization.Encoding.PEM).decode()
    key_pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                serialization.NoEncryption()).decode()
    return cert_pem, key_pem, _fingerprint(cert.public_bytes(serialization.Encoding.DER))


def ensure(db, s: TeamSettings, addrs: list[str]) -> tuple[str, str]:
    """Make the certificate if there is none yet and write both files (key readable by the owner only).
    → (certificate path, key path) for the server."""
    if not s.cert_pem or not s.key_pem:
        s.cert_pem, s.key_pem, s.cert_fingerprint = generate(addrs)
        db.commit()
    TEAM_DIR.mkdir(parents=True, exist_ok=True)
    cert, key = TEAM_DIR / "cert.pem", TEAM_DIR / "key.pem"
    cert.write_text(s.cert_pem)
    fd = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(s.key_pem)
    os.chmod(key, 0o600)
    return str(cert), str(key)
