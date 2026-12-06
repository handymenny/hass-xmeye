"""DVRIP / Sofia transport layer.

Packet layout (little-endian, 20-byte header)::

    offset  size  field
    0       1     0xFF
    1       1     channel (0 for ordinary packets)
    2       2     reserved
    4       4     SessionID
    8       4     sequence number
    12      1     total packets in the reply
    13      1     index of this packet
    14      2     message id
    16      4     payload length
    20      N     payload (JSON + b"\\n\\x00", or raw media)
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import logging
import secrets
import struct
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

from cryptography.hazmat.primitives import padding as symmetric_padding
from cryptography.hazmat.primitives.asymmetric import padding as asymmetric_padding
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from .const import (
    DEFAULT_PORT,
    HEADER_SIZE,
    MAGIC,
    MEDIA_MESSAGES,
    PAYLOAD_TERMINATOR,
    SOFIA_HASH_ALPHABET,
    UNSOLICITED,
    Msg,
)
from .exceptions import ConnectionFailed, DeviceSilent, NotConnected, ProtocolError

_LOGGER = logging.getLogger(__name__)

_HEADER = struct.Struct("<BB2xIIBBHI")
_PRELOGIN_AES_KEY = b"dashoiahfarqdasr"
_RSA_CLAIM_SESSION = 0x0001869F
_RSA_CLAIM_SESSION_TEXT = "0x000001869f"
_RSA_CLAIM_TOTAL_PKT = 0x63

#: Largest payload we are willing to accept, as a guard against garbage.
MAX_PAYLOAD = 64 * 1024 * 1024

#: Value of ``expect`` that accepts a reply with any msgid.
ANY_MESSAGE = 0


def sofia_hash(password: str) -> str:
    """Compute the eight-character Sofia password hash.

    The MD5 of the password is folded pairwise: each pair of bytes is summed,
    taken modulo 62, and used to index the ``0-9A-Za-z`` alphabet.

    >>> sofia_hash("")
    'tlJwpbo6'
    """
    digest = hashlib.md5(password.encode("utf-8")).digest()
    return "".join(
        SOFIA_HASH_ALPHABET[(digest[i] + digest[i + 1]) % 62] for i in range(0, 16, 2)
    )


@dataclass(slots=True)
class Packet:
    """A single DVRIP packet."""

    session: int
    sequence: int
    msgid: int
    payload: bytes
    total: int = 1
    current: int = 0

    @property
    def is_media(self) -> bool:
        """Whether the payload is raw media.

        Decided by msgid alone; payload content is unusable for this.
        """
        return self.msgid in MEDIA_MESSAGES

    @property
    def looks_like_json(self) -> bool:
        """Rough content check. For diagnostics only, never for routing."""
        return self.payload.lstrip()[:1] in (b"{", b"[")

    def json(self) -> Any:
        """Parse the payload as JSON.

        The device terminates JSON with ``\\n\\x00``, and some firmware appends
        extra NUL bytes; all of that is stripped.
        """
        raw = self.payload.rstrip(b"\x00").rstrip(b"\n").rstrip(b"\x00")
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as err:
            raise ProtocolError(
                f"Malformed JSON in message {self.msgid}: {raw[:200]!r}"
            ) from err


def build_packet(
    session: int,
    sequence: int,
    msgid: int,
    payload: bytes,
    *,
    channel: int = 0,
    total_pkt: int = 0,
    current_pkt: int = 0,
) -> bytes:
    """Build a complete packet for sending."""
    return (
        _HEADER.pack(
            MAGIC, channel, session, sequence, total_pkt, current_pkt, msgid, len(payload)
        )
        + payload
    )


def encode_json_payload(data: Any) -> bytes:
    """Serialise a JSON payload the way the device expects it."""
    return _encode_json_body(data) + PAYLOAD_TERMINATOR


def _encode_json_body(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


@dataclass
class _Pending:
    """A request awaiting its reply."""

    sequence: int
    expected: int | None
    future: asyncio.Future[Packet]


#: How often a lagging media consumer may be complained about, in seconds.
#: Dropping the oldest packet is the designed response to a brief stall — for
#: live video a fresh frame beats a stale one — so the first word is useful and
#: the next thousand are not. A line every hundred drops produced 444,512
#: warnings in six days from sessions that were never going to recover.
DROP_REPORT_INTERVAL = 60.0


@dataclass
class DvripConnection:
    """An asynchronous connection to the device.

    One request at a time, serialised by an ``asyncio.Lock``. A background task
    reads packets and routes them: replies to futures, unsolicited messages
    (alarms, forced logout) to ``on_event``, binary media to a queue.
    """

    host: str
    port: int = DEFAULT_PORT
    timeout: float = 10.0
    connect_timeout: float = 5.0
    on_event: Callable[[Packet], None] | None = None

    session: int = 0
    _reader: asyncio.StreamReader | None = field(default=None, repr=False)
    _writer: asyncio.StreamWriter | None = field(default=None, repr=False)
    _sequence: int = field(default=0, repr=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    _pending: _Pending | None = field(default=None, repr=False)
    _reader_task: asyncio.Task | None = field(default=None, repr=False)
    _media_queue: asyncio.Queue[Packet | None] | None = field(default=None, repr=False)
    _closing: bool = field(default=False, repr=False)
    _desynced: bool = field(default=False, repr=False)
    #: How many media packets had to be dropped because the consumer lagged.
    dropped_media: int = field(default=0, repr=False)
    _dropped_said_at: float | None = field(default=None, repr=False)
    _dropped_said: int = field(default=0, repr=False)
    #: Whether media was ever collected on this connection, which is what tells
    #: "the stream has ended" from "you never started one".
    _media_seen: bool = field(default=False, repr=False)
    communicate_key: str | None = field(default=None, repr=False)
    data_use_aes: bool = field(default=False, repr=False)
    not_encrypt_msg_ids: frozenset[int] = field(default_factory=frozenset, repr=False)

    @property
    def connected(self) -> bool:
        return self._writer is not None and not self._writer.is_closing()

    @property
    def desynced(self) -> bool:
        """Whether the connection lost trust after a timeout.

        While this is set, any reply may belong to an abandoned request. The
        correct response is to reconnect.
        """
        return self._desynced

    async def connect(self) -> None:
        """Open the TCP connection and start the background reader."""
        if self.connected:
            return
        self._closing = False
        try:
            self._reader, self._writer = await asyncio.wait_for(
                asyncio.open_connection(self.host, self.port, limit=MAX_PAYLOAD),
                timeout=self.connect_timeout,
            )
        except (TimeoutError, OSError) as err:
            raise ConnectionFailed(f"Could not connect to {self.host}:{self.port}: {err}") from err
        self._sequence = 0
        self._desynced = False
        self.communicate_key = None
        self.data_use_aes = False
        self.not_encrypt_msg_ids = frozenset()
        self._reader_task = asyncio.create_task(
            self._read_loop(), name=f"xmeye-reader-{self.host}"
        )
        _LOGGER.debug("Connected to %s:%s", self.host, self.port)

    async def close(self) -> None:
        """Close the connection and stop the background task."""
        self._closing = True
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001 - ignored while closing
                pass
            self._reader_task = None
        if self._writer is not None:
            try:
                self._writer.close()
                await self._writer.wait_closed()
            except (OSError, asyncio.CancelledError):
                pass
        self._reader = self._writer = None
        self._fail_pending(NotConnected("Connection closed"))
        self._end_media()
        self.communicate_key = None
        self.data_use_aes = False
        self.not_encrypt_msg_ids = frozenset()

    def copy_auth_from(self, other: DvripConnection) -> None:
        """Share an authenticated control session with its media connection."""
        self.session = other.session
        self.communicate_key = other.communicate_key
        self.data_use_aes = other.data_use_aes
        self.not_encrypt_msg_ids = other.not_encrypt_msg_ids

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    async def _read_packet(self) -> Packet:
        assert self._reader is not None
        header = await self._reader.readexactly(HEADER_SIZE)
        magic, _version, session, sequence, total, current, msgid, length = _HEADER.unpack(
            header
        )
        if magic != MAGIC:
            raise ProtocolError(f"Bad magic byte: 0x{magic:02X}")
        if length > MAX_PAYLOAD:
            raise ProtocolError(f"Declared payload length is too large: {length}")
        payload = await self._reader.readexactly(length) if length else b""
        return Packet(
            session=session,
            sequence=sequence,
            msgid=msgid,
            payload=payload,
            total=total,
            current=current,
        )

    async def _read_loop(self) -> None:
        try:
            while True:
                packet = await self._read_packet()
                if packet.session:
                    self.session = packet.session
                if packet.msgid not in MEDIA_MESSAGES:
                    _LOGGER.debug(
                        "Received DVRIP packet from %s: msgid=%d, sequence=%d, "
                        "session=0x%08X, payload_len=%d",
                        self.host,
                        packet.msgid,
                        packet.sequence,
                        packet.session,
                        len(packet.payload),
                    )
                if (
                    self.communicate_key is not None
                    and packet.msgid not in self.not_encrypt_msg_ids
                    and packet.msgid not in MEDIA_MESSAGES
                ):
                    is_plain_json = packet.payload.lstrip(b"\x00\r\n\t ").startswith(b"{")
                    if not self.data_use_aes and not is_plain_json:
                        _LOGGER.debug(
                            "Attempting AES decryption despite DataUseAES=False "
                            "(host=%s, msgid=%d, session=0x%08X, payload_len=%d)",
                            self.host,
                            packet.msgid,
                            packet.session,
                            len(packet.payload),
                        )
                    try:
                        packet.payload = _decrypt_aes_or_plain_json(
                            packet.payload, self.communicate_key.encode("ascii")
                        )
                    except ProtocolError:
                        _LOGGER.debug(
                            "Could not decrypt DVRIP packet from %s "
                            "(msgid=%d, session=0x%08X, payload_len=%d)",
                            self.host,
                            packet.msgid,
                            packet.session,
                            len(packet.payload),
                        )
                        raise
                self._dispatch(packet)
        except asyncio.CancelledError:
            raise
        except (asyncio.IncompleteReadError, ConnectionResetError, OSError) as err:
            if not self._closing:
                _LOGGER.debug("Connection to %s dropped: %s", self.host, err)
            self._fail_pending(ConnectionFailed(f"Connection dropped: {err}"))
            self._end_media()
        except ProtocolError as err:
            _LOGGER.warning("Protocol error from %s: %s", self.host, err)
            self._fail_pending(err)

    def _dispatch(self, packet: Packet) -> None:
        pending = self._pending
        # Correlation is only possible by msgid: DVRIP carries no request id.
        # The sequence number does NOT mirror ours — the firmware keeps its own
        # counter, which matches only while every request gets exactly one
        # reply. On OPMonitor the two diverge.
        answers_pending = (
            pending is not None
            and not pending.future.done()
            and (pending.expected is None or packet.msgid == pending.expected)
        )
        if answers_pending:
            if packet.sequence != pending.sequence:
                _LOGGER.debug(
                    "Sequence number diverged: sent %d, received %d",
                    pending.sequence,
                    packet.sequence,
                )
            self._pending = None
            pending.future.set_result(packet)
            return

        # Only msgid decides whether this is media; see the MEDIA_MESSAGES note.
        if self._media_queue is not None and packet.msgid in MEDIA_MESSAGES:
            try:
                self._media_queue.put_nowait(packet)
            except asyncio.QueueFull:
                # The consumer is behind. For live video a fresh frame beats a stale
                # one, so make room by discarding the oldest packet.
                try:
                    self._media_queue.get_nowait()
                    self._media_queue.put_nowait(packet)
                except (asyncio.QueueEmpty, asyncio.QueueFull):
                    pass
                self.dropped_media += 1
                now = time.monotonic()
                # "Never said anything yet" is None rather than zero, because
                # monotonic() counts from boot: on a machine that has just
                # started, zero is a time less than an interval ago, and the
                # first report — the one worth having — was swallowed. Caught by
                # CI, whose runners are always freshly booted.
                said_at = self._dropped_said_at
                if said_at is None or now - said_at >= DROP_REPORT_INTERVAL:
                    _LOGGER.warning(
                        "Media consumer on %s is behind: %d packets dropped in the "
                        "last %.0fs, %d since the stream started",
                        self.host,
                        self.dropped_media - self._dropped_said,
                        0.0 if said_at is None else now - said_at,
                        self.dropped_media,
                    )
                    self._dropped_said_at = now
                    self._dropped_said = self.dropped_media
            return

        if packet.msgid in UNSOLICITED or self.on_event is not None:
            if self.on_event is not None:
                try:
                    self.on_event(packet)
                except Exception:  # noqa: BLE001 - a user callback must not kill the reader
                    _LOGGER.exception("Event handler raised")
            return

        _LOGGER.debug(
            "Packet with no recipient: msgid=%s len=%s", packet.msgid, len(packet.payload)
        )

    def _fail_pending(self, err: Exception) -> None:
        pending, self._pending = self._pending, None
        if pending is not None and not pending.future.done():
            pending.future.set_exception(err)

    # ------------------------------------------------------------------
    # Requests
    # ------------------------------------------------------------------

    async def send(
        self,
        msgid: int,
        payload: Any = b"",
        *,
        session: int | None = None,
        channel: int = 0,
        total_pkt: int = 0,
        current_pkt: int = 0,
    ) -> int:
        """Send a packet without waiting for a reply. Returns the sequence number used."""
        if not self.connected:
            raise NotConnected("Not connected")
        assert self._writer is not None
        is_json = not isinstance(payload, bytes | bytearray)
        raw = payload if not is_json else encode_json_payload(payload)
        communicate_key = self.communicate_key
        encrypted = False
        if (
            is_json
            and self.data_use_aes
            and communicate_key is not None
            and msgid not in self.not_encrypt_msg_ids
        ):
            raw = (
                _aes_encrypt_base64(
                    _encode_json_body(payload), communicate_key.encode("ascii")
                )
                + b"\x00"
            )
            encrypted = True
        packet_channel = 1 if self.data_use_aes and communicate_key is not None else channel
        sequence = self._sequence
        packet_session = self.session if session is None else session
        if msgid not in MEDIA_MESSAGES:
            _LOGGER.debug(
                "Sending DVRIP packet to %s: msgid=%d, sequence=%d, "
                "session=0x%08X, channel=%d, payload_len=%d, encrypted=%s",
                self.host,
                msgid,
                sequence,
                packet_session,
                packet_channel,
                len(raw),
                encrypted,
            )
        self._writer.write(
            build_packet(
                packet_session,
                sequence,
                msgid,
                bytes(raw),
                channel=packet_channel,
                total_pkt=total_pkt,
                current_pkt=current_pkt,
            )
        )
        self._sequence += 1
        await self._writer.drain()
        return sequence

    async def request(
        self,
        msgid: int,
        payload: Any = b"",
        *,
        expect: int | None = None,
        timeout: float | None = None,
        session: int | None = None,
        channel: int = 0,
        total_pkt: int = 0,
        current_pkt: int = 0,
    ) -> Packet:
        """Send a request and wait for its reply.

        By default ``msgid + 1`` is expected, which is how the device numbers
        replies. Pass ``expect=ANY_MESSAGE`` to accept any msgid: a few commands
        (``OPMonitor``, ``OPPlayBack``) do not follow that rule.
        """
        if not self.connected:
            raise NotConnected("Not connected")
        expected = msgid + 1 if expect is None else expect
        async with self._lock:
            loop = asyncio.get_running_loop()
            future: asyncio.Future[Packet] = loop.create_future()
            # Register the pending request BEFORE sending: the reply can arrive
            # before we return from await drain().
            self._pending = _Pending(
                sequence=self._sequence, expected=expected or None, future=future
            )
            try:
                await self.send(
                    msgid,
                    payload,
                    session=session,
                    channel=channel,
                    total_pkt=total_pkt,
                    current_pkt=current_pkt,
                )
                return await asyncio.wait_for(future, timeout or self.timeout)
            except TimeoutError as err:
                # The protocol has no correlation id, so after a timeout there is
                # no way to tell "no reply is coming" from "the reply is late". A
                # late reply would be handed to the next request as its own, so the
                # only honest option is to treat the connection as desynchronised.
                self._desynced = True
                raise DeviceSilent(
                    f"Device did not answer message {msgid} within {timeout or self.timeout}s"
                ) from err
            finally:
                if self._pending is not None and self._pending.future is future:
                    self._pending = None

    async def request_json(
        self,
        msgid: int,
        payload: Any = b"",
        *,
        expect: int | None = None,
        timeout: float | None = None,
        session: int | None = None,
        channel: int = 0,
        total_pkt: int = 0,
        current_pkt: int = 0,
    ) -> dict[str, Any]:
        """Same as :meth:`request`, but parses the JSON reply."""
        packet = await self.request(
            msgid,
            payload,
            expect=expect,
            timeout=timeout,
            session=session,
            channel=channel,
            total_pkt=total_pkt,
            current_pkt=current_pkt,
        )
        data = packet.json()
        if not isinstance(data, dict):
            raise ProtocolError(f"Expected a JSON object, got {type(data).__name__}")
        return data

    # ------------------------------------------------------------------
    # Media stream
    # ------------------------------------------------------------------

    def enable_media(self, maxsize: int = 1024) -> None:
        """Start collecting raw (non-JSON) packets into a queue.

        Call this BEFORE the command that starts the stream, or the first
        packets are lost.
        """
        self._media_queue = asyncio.Queue(maxsize=maxsize)
        self._media_seen = True
        self.dropped_media = 0
        self._dropped_said_at = None
        self._dropped_said = 0

    def _end_media(self) -> None:
        """Push the end-of-stream sentinel, whatever state the queue is in.

        ``put_nowait`` raises on a full queue, and a full queue is exactly the
        state this is reached in when a consumer has stalled. Every caller here
        is winding something down, and none of them can afford to raise:
        :meth:`disable_media` runs *before* the socket close in
        ``_MediaSession.close``, so a raise there skipped the close and left the
        connection open, still receiving, still dropping — one stall became six
        days of warnings from a session nothing could reach any more.

        The sentinel is the only thing still worth delivering, so a packet is
        thrown away to make room for it.
        """
        queue = self._media_queue
        if queue is None:
            return
        try:
            queue.put_nowait(None)
        except asyncio.QueueFull:
            try:
                queue.get_nowait()
                queue.put_nowait(None)
            except (asyncio.QueueEmpty, asyncio.QueueFull):  # pragma: no cover - racing
                pass

    def disable_media(self) -> None:
        """Stop collecting media packets and wake the reader.

        The queue is released as well as drained. Leaving it in place meant the
        reader went on filling a queue nobody was left to empty, counting every
        packet as a "consumer is behind" drop for as long as the connection
        lived.
        """
        self._end_media()
        self._media_queue = None

    async def next_media(self, timeout: float | None = None) -> Packet | None:
        """Wait for the next media packet.

        Returns ``None`` when the stream ends or ``timeout`` expires.
        """
        queue = self._media_queue
        if queue is None:
            # Releasing the queue is how a stream ends now, so a caller that
            # asks once more gets the end of the stream rather than an error.
            # Never having enabled media at all is still a mistake worth saying.
            if self._media_seen:
                return None
            raise NotConnected("Call enable_media() first")
        if timeout is None:
            return await queue.get()
        try:
            return await asyncio.wait_for(queue.get(), timeout)
        except TimeoutError:
            return None

    async def media_packets(self) -> AsyncIterator[Packet]:
        """Iterate raw packets: video, audio, archive download.

        Requires a prior :meth:`enable_media`. Ends when the connection closes
        or :meth:`disable_media` is called.
        """
        queue = self._media_queue
        if queue is None:
            raise NotConnected("Call enable_media() first")
        while True:
            packet = await queue.get()
            if packet is None:
                return
            yield packet


def login_payload(username: str, password: str, *, hashed: bool = False) -> dict[str, str]:
    """Build the payload for :attr:`Msg.LOGIN`."""
    return {
        "EncryptType": "MD5",
        "LoginType": "DVRIP-Web",
        "PassWord": password if hashed else sofia_hash(password),
        "UserName": username,
    }


def _aes_encrypt_base64(payload: bytes, key: bytes) -> bytes:
    padder = symmetric_padding.PKCS7(algorithms.AES.block_size).padder()
    padded = padder.update(payload) + padder.finalize()
    encryptor = Cipher(algorithms.AES(key), modes.CBC(b"\x00" * 16)).encryptor()
    encrypted = encryptor.update(padded) + encryptor.finalize()
    return base64.b64encode(encrypted)


def _aes_decrypt_base64(payload: bytes, key: bytes) -> bytes:
    encoded = payload.strip(b"\x00\r\n\t ")
    try:
        ciphertext = base64.b64decode(encoded, validate=True)
        if not ciphertext or len(ciphertext) % 16:
            raise ValueError("invalid AES ciphertext length")
        decryptor = Cipher(algorithms.AES(key), modes.CBC(b"\x00" * 16)).decryptor()
        padded = decryptor.update(ciphertext) + decryptor.finalize()
        unpadder = symmetric_padding.PKCS7(algorithms.AES.block_size).unpadder()
        try:
            plaintext = unpadder.update(padded) + unpadder.finalize()
        except ValueError:
            return padded.rstrip(b"\x00\r\n ")
        return plaintext
    except (binascii.Error, ValueError) as err:
        raise ProtocolError("Invalid AES-encrypted DVRIP payload") from err


def _decrypt_aes_or_plain_json(payload: bytes, key: bytes) -> bytes:
    """Decrypt AES payloads, preserving firmware replies sent as plain JSON."""
    if payload.lstrip(b"\x00\r\n\t ").startswith(b"{"):
        return payload
    return _aes_decrypt_base64(payload, key)


def _decode_claim(packet: Packet) -> dict[str, Any]:
    try:
        plaintext = _decrypt_aes_or_plain_json(packet.payload, _PRELOGIN_AES_KEY)
    except ProtocolError:
        _LOGGER.debug(
            "Could not decrypt RSA login claim response "
            "(msgid=%d, payload_len=%d)",
            packet.msgid,
            len(packet.payload),
        )
        raise
    try:
        data = json.loads(plaintext.decode("utf-8").rstrip("\x00\n"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ProtocolError("Invalid JSON in RSA login claim response") from err
    if not isinstance(data, dict):
        raise ProtocolError("Expected a JSON object in RSA login claim response")
    return data


def _parse_rsa_public_key(value: str) -> rsa.RSAPublicKey:
    try:
        modulus_hex, exponent_hex = value.strip().split(",")
        modulus = int(modulus_hex.removeprefix("0x"), 16)
        exponent = int(exponent_hex.removeprefix("0x"), 16)
        return rsa.RSAPublicNumbers(exponent, modulus).public_key()
    except (AttributeError, ValueError, TypeError) as err:
        raise ProtocolError("Invalid RSA public key in login claim") from err


def _rsa_encrypt_hex(public_key: rsa.RSAPublicKey, value: str) -> str:
    return public_key.encrypt(
        value.encode("utf-8"), asymmetric_padding.PKCS1v15()
    ).hex().upper()


def _decode_session_id(value: Any) -> int | None:
    if isinstance(value, str):
        try:
            return int(value, 16)
        except ValueError as err:
            raise ProtocolError("Invalid SessionID in login response") from err
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if value is None:
        return None
    raise ProtocolError("Invalid SessionID in login response")


def _parse_not_encrypt_msg_ids(value: Any) -> frozenset[int]:
    if value is None:
        return frozenset()
    if not isinstance(value, list):
        raise ProtocolError("Invalid NotEncryptMsgID in login response")
    try:
        msg_ids = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, str | int):
                raise ValueError("message id must be a string or integer")
            msg_ids.append(
                int(item, 16 if item.lower().startswith("0x") else 10)
                if isinstance(item, str)
                else item
            )
        return frozenset(msg_ids)
    except (AttributeError, TypeError, ValueError) as err:
        raise ProtocolError("Invalid NotEncryptMsgID in login response") from err


async def authenticate(
    connection: DvripConnection,
    username: str,
    password: str,
    *,
    prefer_rsa: bool = False,
) -> dict[str, Any]:
    """Log in, optionally skipping directly to RSA-Web authentication."""
    if not prefer_rsa:
        reply = await connection.request_json(Msg.LOGIN, login_payload(username, password))
        if reply.get("Ret") != 124:
            if reply.get("Ret") in (0, 100):
                _adopt_session_id(connection, reply)
            return reply

    claim_payload = {
        "Name": "OPMonitor",
        "OPMonitor": {
            "Action": "Claim",
            "Parameter": {
                "Channel": 0,
                "CombinMode": "CONNECT_ALL",
                "StreamType": "Main",
                "TransMode": "TCP",
            },
        },
        "SessionID": _RSA_CLAIM_SESSION_TEXT,
    }
    claim_packet = await connection.request(
        Msg.MONITOR_CLAIM,
        claim_payload,
        expect=Msg.MONITOR_CLAIM_RSP,
        session=_RSA_CLAIM_SESSION,
        channel=1,
        total_pkt=_RSA_CLAIM_TOTAL_PKT,
    )
    claim = _decode_claim(claim_packet)
    if claim.get("Ret") not in (0, 100):
        return claim
    if not isinstance(claim.get("PublicKey"), str) or not claim["PublicKey"]:
        raise ProtocolError("RSA login claim did not include a public key")

    public_key = _parse_rsa_public_key(claim["PublicKey"])
    communicate_key = "".join(
        secrets.choice(SOFIA_HASH_ALPHABET) for _ in range(16)
    )
    rsa_login = {
        "EncryptType": "MD5",
        "LoginType": "DVRIP-Web",
        "UserName": _rsa_encrypt_hex(public_key, username),
        "PassWord": _rsa_encrypt_hex(public_key, sofia_hash(password)),
        "CommunicateKey": _rsa_encrypt_hex(public_key, communicate_key),
        "UserAgent": "",
    }
    reply = await connection.request_json(Msg.LOGIN, rsa_login, session=0)
    if reply.get("Ret") not in (0, 100):
        return reply

    connection.communicate_key = communicate_key
    encryption_types = claim.get("DataEncryptionType")
    claim_supports_aes = isinstance(encryption_types, dict) and any(
        encryption_types.get(name) is True for name in ("AES", "AESV2")
    )
    connection.data_use_aes = reply.get("DataUseAES") is True or claim_supports_aes
    connection.not_encrypt_msg_ids = (
        _parse_not_encrypt_msg_ids(claim.get("NotEncryptMsgID"))
        | _parse_not_encrypt_msg_ids(reply.get("NotEncryptMsgID"))
    )
    _LOGGER.debug(
        "RSA login to %s negotiated DataUseAES=%s, claim AES=%s, "
        "effective AES=%s, NotEncryptMsgID=%s",
        connection.host,
        reply.get("DataUseAES"),
        claim_supports_aes,
        connection.data_use_aes,
        sorted(connection.not_encrypt_msg_ids),
    )
    _adopt_session_id(connection, reply)
    return reply


def _adopt_session_id(connection: DvripConnection, reply: dict[str, Any]) -> None:
    session_id = _decode_session_id(reply.get("SessionID"))
    if session_id is not None:
        connection.session = session_id


__all__ = [
    "DvripConnection",
    "Msg",
    "Packet",
    "authenticate",
    "build_packet",
    "encode_json_payload",
    "login_payload",
    "sofia_hash",
]
