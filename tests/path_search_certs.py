"""
In-process X.509 certificate generation helpers for the bounded path search
tests.

Everything here is generated offline with ``cryptography`` and converted to
``asn1crypto`` objects, so the resulting tests do not touch the network and do
not depend on any fixture files. The helper is also used by the runnable demo
script in ``examples/path_search_budget_demo.py``.
"""

import datetime
from typing import Dict, List, Optional

from asn1crypto import x509 as asn1_x509
from cryptography import x509 as cx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

# All generated certificates share this validity window; tests validate at a
# moment squarely inside it.
NOT_BEFORE = datetime.datetime(2020, 1, 1)
NOT_AFTER = datetime.datetime(2035, 1, 1)
VALIDATION_MOMENT = datetime.datetime(2025, 6, 1, tzinfo=datetime.timezone.utc)


def _name(cn: str) -> cx.Name:
    return cx.Name([cx.NameAttribute(NameOID.COMMON_NAME, cn)])


class CertFactory:
    """
    Small helper that caches keys and builds certificates with explicit
    issuer/signer control. This is what makes cross-signing scenarios (same
    subject and/or same key, multiple certificates) easy to express.
    """

    def __init__(self):
        self._keys: Dict[str, rsa.RSAPrivateKey] = {}
        self._serial = 1000

    def key(self, label: str) -> rsa.RSAPrivateKey:
        try:
            return self._keys[label]
        except KeyError:
            key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
            self._keys[label] = key
            return key

    def _next_serial(self) -> int:
        self._serial += 1
        return self._serial

    def make(
        self,
        subject_cn: str,
        issuer_cn: str,
        signer_label: str,
        *,
        ca: bool = False,
        public_key_label: Optional[str] = None,
        san: Optional[List[str]] = None,
        permitted_dns: Optional[List[str]] = None,
        excluded_dns: Optional[List[str]] = None,
        serial: Optional[int] = None,
        spoofed_ski_from_label: Optional[str] = None,
        omit_aki: bool = False,
    ) -> asn1_x509.Certificate:
        """
        Build a certificate.

        :param subject_cn:
            Subject common name.
        :param issuer_cn:
            Issuer common name (the DN written into the certificate).
        :param signer_label:
            Label of the private key used to sign the certificate.
        :param ca:
            Whether the certificate is a CA certificate.
        :param public_key_label:
            Label of the private key whose public part goes into the
            certificate. Defaults to ``signer_label``, but can be set
            independently to build a cross-signed certificate that carries a
            key different from the one that signed it.
        :param san:
            Optional list of DNS subject alternative names.
        :param permitted_dns:
            Optional list of permitted DNS name-constraint subtrees.
        :param excluded_dns:
            Optional list of excluded DNS name-constraint subtrees.
        :param serial:
            Explicit serial number (useful to keep cross-signed certs distinct).
        :param spoofed_ski_from_label:
            If set, advertise the subject key identifier of the key with this
            label instead of the certificate's actual key. This models a CA
            whose published SKI is wrong, which forces the path builder to try
            a candidate issuer whose signature check will fail.
        :param omit_aki:
            If set, do not emit an authority key identifier extension. This
            lets a child certificate reference *any* same-named issuer, forcing
            the builder to consider candidate issuers with different keys.
        """

        signer_key = self.key(signer_label)
        subject_key = self.key(public_key_label or signer_label)

        ski_public_key = self.key(
            spoofed_ski_from_label
            if spoofed_ski_from_label is not None
            else (public_key_label or signer_label)
        ).public_key()

        builder = (
            cx.CertificateBuilder()
            .subject_name(_name(subject_cn))
            .issuer_name(_name(issuer_cn))
            .public_key(subject_key.public_key())
            .serial_number(serial if serial is not None else self._next_serial())
            .not_valid_before(NOT_BEFORE)
            .not_valid_after(NOT_AFTER)
            .add_extension(
                cx.BasicConstraints(ca=ca, path_length=None), critical=True
            )
            # SKI identifies the key carried by this certificate; AKI identifies
            # the key that *signed* it. For a cross-signed certificate the two
            # therefore differ, which is exactly the situation that makes
            # cross-signing work.
            .add_extension(
                cx.SubjectKeyIdentifier.from_public_key(ski_public_key),
                critical=False,
            )
        )
        if not omit_aki:
            builder = builder.add_extension(
                cx.AuthorityKeyIdentifier.from_issuer_public_key(
                    signer_key.public_key()
                ),
                critical=False,
            )
        if san:
            builder = builder.add_extension(
                cx.SubjectAlternativeName([cx.DNSName(name) for name in san]),
                critical=False,
            )
        if permitted_dns is not None or excluded_dns is not None:
            builder = builder.add_extension(
                cx.NameConstraints(
                    permitted_subtrees=(
                        [cx.DNSName(name) for name in permitted_dns]
                        if permitted_dns is not None
                        else None
                    ),
                    excluded_subtrees=(
                        [cx.DNSName(name) for name in excluded_dns]
                        if excluded_dns is not None
                        else None
                    ),
                ),
                critical=True,
            )

        cert = builder.sign(signer_key, hashes.SHA256())
        der = cert.public_bytes(serialization.Encoding.DER)
        return asn1_x509.Certificate.load(der)


def self_signed_root(factory: CertFactory, cn: str, label: str):
    return factory.make(cn, cn, label, ca=True)
