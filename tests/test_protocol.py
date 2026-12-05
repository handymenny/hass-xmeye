"""Transport layer tests: no real device, only a fake server."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import struct

import pytest
from cryptography.hazmat.primitives.asymmetric import padding as rsa_padding
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from xmeye import protocol
from xmeye.const import HEADER_SIZE, MAGIC, Msg
from xmeye.exceptions import DeviceSilent, LoginFailed, NotConnected, UnsupportedFeature
from xmeye.protocol import (
    DROP_REPORT_INTERVAL,
    DvripConnection,
    Packet,
    build_packet,
    encode_json_payload,
    login_payload,
    sofia_hash,
)

_HEADER = struct.Struct("<BB2xIIBBHI")


# ----------------------------------------------------------------------
# Pure functions
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("password", "expected"),
    [
        ("", "tlJwpbo6"),  # the canonical vector: an empty password
        ("admin", "6QNMIQGe"),
        ("123456", "nTBCS19C"),
        ("tluafed", "OxhlwSG8"),
    ],
)
def test_sofia_hash(password: str, expected: str) -> None:
    assert sofia_hash(password) == expected


def test_sofia_hash_length_and_alphabet() -> None:
    value = sofia_hash("any password at all")
    assert len(value) == 8
    assert value.isalnum()


def test_login_payload_hashes_password() -> None:
    payload = login_payload("admin", "secret")
    assert payload["PassWord"] == sofia_hash("secret")
    assert payload["UserName"] == "admin"
    assert payload["EncryptType"] == "MD5"


def test_login_payload_accepts_ready_hash() -> None:
    payload = login_payload("admin", "tlJwpbo6", hashed=True)
    assert payload["PassWord"] == "tlJwpbo6"


def test_build_packet_layout() -> None:
    raw = build_packet(session=0x51, sequence=7, msgid=Msg.LOGIN, payload=b"abc")
    magic, version, session, sequence, total, current, msgid, length = _HEADER.unpack(
        raw[:HEADER_SIZE]
    )
    assert magic == MAGIC
    assert version == 0
    assert (session, sequence, msgid, length) == (0x51, 7, int(Msg.LOGIN), 3)
    assert (total, current) == (0, 0)
    assert raw[HEADER_SIZE:] == b"abc"


def test_encode_json_payload_terminator() -> None:
    raw = encode_json_payload({"Name": "X"})
    assert raw.endswith(b"\x0a\x00")
    assert json.loads(raw[:-2]) == {"Name": "X"}


def test_encode_json_payload_keeps_unicode() -> None:
    raw = encode_json_payload({"Name": "Küche 日本"})  # non-ASCII on purpose
    assert "Küche 日本".encode() in raw


def test_aes_decrypt_accepts_non_pkcs7_padding() -> None:
    key = b"0123456789abcdef"
    payload = b'{"Ret":100}\x00'
    padded = payload + b"\x00" * (-len(payload) % 16)
    encryptor = Cipher(algorithms.AES(key), modes.CBC(b"\x00" * 16)).encryptor()
    ciphertext = encryptor.update(padded) + encryptor.finalize()

    assert protocol._aes_decrypt_base64(base64.b64encode(ciphertext), key) == payload.rstrip(
        b"\x00"
    )


def test_packet_json_strips_terminator() -> None:
    packet = Packet(session=1, sequence=0, msgid=1001, payload=b'{"Ret":100}\x0a\x00')
    assert packet.json() == {"Ret": 100}


def test_packet_json_tolerates_extra_nuls() -> None:
    packet = Packet(session=1, sequence=0, msgid=1001, payload=b'{"Ret":100}\x0a\x00\x00\x00')
    assert packet.json() == {"Ret": 100}


def test_media_is_detected_by_msgid_not_content() -> None:
    """Regression: a keyframe continuation may start with ``{`` and still be media."""
    chunk = Packet(session=1, sequence=0, msgid=Msg.MONITOR_DATA, payload=b'{\x9a\x00\xff')
    assert chunk.is_media
    assert chunk.looks_like_json  # which is why content is useless for routing

    reply = Packet(session=1, sequence=0, msgid=1001, payload=b'{"Ret":100}')
    assert not reply.is_media


# ----------------------------------------------------------------------
# Fake server
# ----------------------------------------------------------------------


class FakeDevice:
    """A minimal DVRIP server for checking how the client behaves."""

    def __init__(self) -> None:
        self.server: asyncio.AbstractServer | None = None
        self.port = 0
        self.reply_session = 0x51
        self.received: list[Packet] = []
        #: msgid -> how many first requests to ignore (imitating a silent firmware)
        self.silent_for: dict[int, int] = {}
        #: msgid -> reply delay in seconds
        self.delay_for: dict[int, float] = {}
        #: payloads to send as media after the next reply
        self.media_payloads: list[bytes] = []
        self.legacy_login_ret: int | None = None
        self.rsa_private_key: rsa.RSAPrivateKey | None = None
        self.rsa_login_ret = 100
        self.claim_ret = 100
        self.claim_plaintext = False
        self.rsa_data_use_aes = False
        self.rsa_accept_aes_requests = False
        self.rsa_claim_data_encryption_type: dict[str, bool] = {}
        self.rsa_claim_not_encrypt_msg_ids: list[int] = []
        self.rsa_not_encrypt_msg_ids: list[int] = []
        self.rsa_plaintext_msg_ids: list[int] = []
        self.rsa_encrypted_msg_ids: list[int] = []
        self.rsa_login_values: list[dict[str, str]] = []
        self.unsupported_sysinfo: set[str] = set()
        self.unsupported_commands: dict[tuple[int, str], int] = {}
        self.received_headers: list[tuple[int, int, int, int, int, int]] = []
        self._writers: set[asyncio.StreamWriter] = set()

    async def start(self) -> None:
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
        writers = tuple(self._writers)
        for writer in writers:
            writer.close()
        for writer in writers:
            await writer.wait_closed()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._writers.add(writer)
        try:
            while True:
                header = await reader.readexactly(HEADER_SIZE)
                _, channel, session, sequence, total, current, msgid, length = _HEADER.unpack(
                    header
                )
                payload = await reader.readexactly(length) if length else b""
                self.received.append(Packet(session, sequence, msgid, payload))
                self.received_headers.append(
                    (channel, total, current, session, msgid, sequence)
                )

                if self.silent_for.get(msgid, 0) > 0:
                    self.silent_for[msgid] -= 1
                    continue
                if delay := self.delay_for.get(msgid):
                    await asyncio.sleep(delay)

                body: dict = {"Ret": 100, "SessionID": "0x00000051"}
                response_payload: bytes | None = None
                if msgid == Msg.LOGIN:
                    request = json.loads(payload.rstrip(b"\x00\n"))
                    if (
                        request.get("LoginType") == "DVRIP-Web"
                        and "CommunicateKey" not in request
                    ):
                        body["Ret"] = self.legacy_login_ret or 100
                    elif (
                        request.get("LoginType") == "DVRIP-Web"
                        and "CommunicateKey" in request
                    ):
                        assert self.rsa_private_key is not None
                        self.rsa_login_values.append(
                            {
                                field: self.rsa_private_key.decrypt(
                                    bytes.fromhex(request[field]), rsa_padding.PKCS1v15()
                                ).decode()
                                for field in ("UserName", "PassWord", "CommunicateKey")
                            }
                        )
                        body |= {
                            "Ret": self.rsa_login_ret,
                            "AliveInterval": 21,
                            "ChannelNum": 4,
                            "DataUseAES": self.rsa_data_use_aes,
                            "NotEncryptMsgID": self.rsa_not_encrypt_msg_ids,
                            "SessionID": "0x00000018",
                        }
                    else:
                        body |= {
                            "AliveInterval": 21,
                            "ChannelNum": 32,
                            "DataUseAES": False,
                        }
                elif msgid == Msg.MONITOR_CLAIM:
                    public_numbers = (
                        self.rsa_private_key.public_key().public_numbers()
                        if self.rsa_private_key is not None
                        else None
                    )
                    body = {
                        "Ret": self.claim_ret,
                        "PublicKey": (
                            f"{public_numbers.n:X},{public_numbers.e:X}"
                            if public_numbers is not None and self.claim_ret == 100
                            else ""
                        ),
                        "LoginEncryptionType": {"MD5": True, "NONE": True, "RSA": True},
                        "DataEncryptionType": self.rsa_claim_data_encryption_type,
                        "NotEncryptMsgID": self.rsa_claim_not_encrypt_msg_ids,
                    }
                    claim_payload = encode_json_payload(body)
                    response_payload = (
                        claim_payload
                        if self.claim_plaintext
                        else protocol._aes_encrypt_base64(
                            claim_payload, b"dashoiahfarqdasr"
                        )
                    )
                else:
                    not_encrypt_msg_ids = set(self.rsa_claim_not_encrypt_msg_ids) | set(
                        self.rsa_not_encrypt_msg_ids
                    )
                    if (
                        (self.rsa_data_use_aes or self.rsa_accept_aes_requests)
                        and self.rsa_private_key is not None
                        and msgid not in not_encrypt_msg_ids
                    ):
                        payload = protocol._aes_decrypt_base64(
                            payload, self.rsa_login_values[0]["CommunicateKey"].encode()
                        )
                    request = json.loads(payload.rstrip(b"\x00\n")) if length else {}
                    name = request.get("Name", "")
                    if msgid == Msg.SYSINFO and name in self.unsupported_sysinfo:
                        body["Ret"] = 102
                    elif (msgid, name) in self.unsupported_commands:
                        body["Ret"] = self.unsupported_commands[(msgid, name)]
                    else:
                        body["Name"] = name
                        if name:
                            body[name] = {"echo": name}
                    if (
                        self.rsa_private_key is not None
                        and msgid + 1 not in not_encrypt_msg_ids
                        and msgid + 1 not in self.rsa_plaintext_msg_ids
                        and (
                            self.rsa_data_use_aes
                            or msgid + 1 in self.rsa_encrypted_msg_ids
                        )
                    ):
                        response_payload = protocol._aes_encrypt_base64(
                            encode_json_payload(body),
                            self.rsa_login_values[0]["CommunicateKey"].encode(),
                        )
                # real firmware numbers its packets with its own counter; here
                # the two match because each request gets exactly one reply
                writer.write(
                    build_packet(
                        self.reply_session,
                        sequence,
                        msgid + 1,
                        response_payload or encode_json_payload(body),
                    )
                )
                for chunk in self.media_payloads:
                    writer.write(build_packet(0x51, 0, Msg.MONITOR_DATA, chunk))
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionResetError):
            pass
        finally:
            self._writers.discard(writer)
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass


@pytest.fixture
async def device():
    fake = FakeDevice()
    await fake.start()
    yield fake
    await fake.stop()


@pytest.fixture
async def conn(device: FakeDevice):
    connection = DvripConnection(host="127.0.0.1", port=device.port, timeout=1.0)
    await connection.connect()
    yield connection
    await connection.close()


async def test_request_returns_matching_response(conn: DvripConnection) -> None:
    reply = await conn.request_json(Msg.LOGIN, login_payload("admin", ""))
    assert reply["Ret"] == 100
    assert conn.session == 0x51


async def test_legacy_login_adopts_session_id_from_json(device: FakeDevice) -> None:
    device.reply_session = 0
    from xmeye import XmeyeClient

    client = XmeyeClient("127.0.0.1", port=device.port, keepalive=False)
    try:
        await client.login()
        assert client._conn.session == 0x51  # noqa: SLF001

        await client.get_sysinfo("SystemInfo")

        request = device.received[-1]
        assert request.session == 0x51
        assert json.loads(request.payload[:-2])["SessionID"] == "0x00000051"
    finally:
        await client.close()


@pytest.mark.parametrize("login_ret", [0, 100])
async def test_ret_124_uses_rsa_login_fallback(device: FakeDevice, login_ret: int) -> None:
    device.legacy_login_ret = 124
    device.rsa_login_ret = login_ret
    device.rsa_private_key = rsa.generate_private_key(public_exponent=65537, key_size=1024)
    from xmeye import XmeyeClient

    client = XmeyeClient(
        "127.0.0.1",
        port=device.port,
        username="nvr-user",
        password="nvr-pass",
        keepalive=False,
    )
    try:
        reply = await client.login()

        assert reply["Ret"] == login_ret
        assert client.session_id == "0x00000018"
        assert [packet.msgid for packet in device.received] == [
            Msg.LOGIN,
            Msg.MONITOR_CLAIM,
            Msg.LOGIN,
        ]
        assert device.received_headers[1] == (
            1,
            0x63,
            0,
            0x0001869F,
            Msg.MONITOR_CLAIM,
            1,
        )
        claim = json.loads(device.received[1].payload[:-2])
        assert claim["SessionID"] == "0x000001869f"
        assert device.rsa_login_values[0]["UserName"] == "nvr-user"
        assert device.rsa_login_values[0]["PassWord"] == sofia_hash("nvr-pass")
        communicate_key = device.rsa_login_values[0]["CommunicateKey"]
        assert len(communicate_key) == 16
        assert communicate_key.isalnum()
        assert client._conn.communicate_key == communicate_key  # noqa: SLF001
        assert device.received[2].payload.startswith(b"{")
        rsa_login = json.loads(device.received[2].payload.rstrip(b"\x00\n"))
        assert rsa_login["LoginType"] == "DVRIP-Web"
    finally:
        await client.close()


async def test_prefer_rsa_skips_legacy_login(device: FakeDevice) -> None:
    device.rsa_private_key = rsa.generate_private_key(public_exponent=65537, key_size=1024)
    from xmeye import XmeyeClient

    client = XmeyeClient(
        "127.0.0.1",
        port=device.port,
        username="nvr-user",
        password="nvr-pass",
        keepalive=False,
        prefer_rsa=True,
    )
    try:
        reply = await client.login()

        assert reply["Ret"] == 100
        assert [packet.msgid for packet in device.received] == [
            Msg.MONITOR_CLAIM,
            Msg.LOGIN,
        ]
        rsa_login = json.loads(device.received[1].payload.rstrip(b"\x00\n"))
        assert rsa_login["LoginType"] == "DVRIP-Web"
        assert device.rsa_login_values[0]["UserName"] == "nvr-user"
    finally:
        await client.close()


async def test_rsa_claim_accepts_plaintext_response(device: FakeDevice) -> None:
    device.legacy_login_ret = 124
    device.claim_plaintext = True
    device.rsa_private_key = rsa.generate_private_key(public_exponent=65537, key_size=1024)
    from xmeye import XmeyeClient

    client = XmeyeClient("127.0.0.1", port=device.port, keepalive=False)
    try:
        reply = await client.login()

        assert reply["Ret"] == 100
        assert len(device.rsa_login_values) == 1
    finally:
        await client.close()


async def test_media_session_uses_rsa_login_fallback(device: FakeDevice) -> None:
    device.legacy_login_ret = 124
    device.rsa_private_key = rsa.generate_private_key(public_exponent=65537, key_size=1024)
    from xmeye.stream import LiveStream

    stream = LiveStream("127.0.0.1", port=device.port, password="nvr-pass")
    try:
        reply = await stream._login()

        assert reply["Ret"] == 100
        assert stream.session_id == "0x00000018"
        assert [packet.msgid for packet in device.received] == [
            Msg.LOGIN,
            Msg.MONITOR_CLAIM,
            Msg.LOGIN,
        ]
    finally:
        await stream.close()


async def test_only_ret_124_triggers_rsa_fallback(device: FakeDevice) -> None:
    device.legacy_login_ret = 203
    from xmeye import XmeyeClient

    client = XmeyeClient("127.0.0.1", port=device.port, keepalive=False)
    with pytest.raises(LoginFailed, match="Ret=203"):
        await client.login()
    with pytest.raises(LoginFailed, match="Ret=203"):
        await client.login()
    assert [packet.msgid for packet in device.received] == [Msg.LOGIN]
    await client.close()


async def test_rsa_claim_failure_stops_before_rsa_login(device: FakeDevice) -> None:
    device.legacy_login_ret = 124
    device.claim_ret = 103
    from xmeye import XmeyeClient

    client = XmeyeClient("127.0.0.1", port=device.port, keepalive=False)
    with pytest.raises(LoginFailed, match="Ret=103"):
        await client.login()
    assert [packet.msgid for packet in device.received] == [
        Msg.LOGIN,
        Msg.MONITOR_CLAIM,
    ]
    await client.close()


async def test_rsa_login_honors_not_encrypt_msg_ids(device: FakeDevice) -> None:
    device.legacy_login_ret = 124
    device.rsa_private_key = rsa.generate_private_key(public_exponent=65537, key_size=1024)
    device.rsa_data_use_aes = True
    device.rsa_not_encrypt_msg_ids = [Msg.CONFIG_GET]
    from xmeye import XmeyeClient

    client = XmeyeClient("127.0.0.1", port=device.port, keepalive=False)
    try:
        await client.login()
        plain_reply = await client._conn.request_json(  # noqa: SLF001
            Msg.CONFIG_GET, {"Name": "PlainRequest"}
        )
        encrypted_reply = await client._conn.request_json(  # noqa: SLF001
            Msg.CONFIG_SET, {"Name": "EncryptedRequest"}
        )

        assert plain_reply["Name"] == "PlainRequest"
        assert encrypted_reply["Name"] == "EncryptedRequest"
        assert device.received[-2].payload.startswith(b"{")
        assert not device.received[-1].payload.startswith(b"{")
        assert device.received_headers[-2][0] == 1
        assert device.received_headers[-1][0] == 1
    finally:
        await client.close()


async def test_claim_aes_capability_enables_channel_and_compact_encryption(
    device: FakeDevice,
) -> None:
    device.legacy_login_ret = 124
    device.rsa_private_key = rsa.generate_private_key(public_exponent=65537, key_size=1024)
    device.rsa_claim_data_encryption_type = {"AES": True}
    device.rsa_claim_not_encrypt_msg_ids = [Msg.CONFIG_GET]
    device.rsa_accept_aes_requests = True
    device.rsa_encrypted_msg_ids = [Msg.SYSINFO_RSP]
    from xmeye import XmeyeClient

    client = XmeyeClient("127.0.0.1", port=device.port, keepalive=False)
    try:
        login = await client.login()
        reply = await client._conn.request_json(  # noqa: SLF001
            Msg.SYSINFO, {"Name": "SystemInfo"}
        )

        assert login["DataUseAES"] is False
        assert client._conn.data_use_aes  # noqa: SLF001
        assert client._conn.not_encrypt_msg_ids == frozenset({Msg.CONFIG_GET})  # noqa: SLF001
        assert reply["Name"] == "SystemInfo"
        assert device.received_headers[-1][0] == 1
        encrypted_payload = device.received[-1].payload
        decoded_payload = protocol._aes_decrypt_base64(
            encrypted_payload,
            device.rsa_login_values[0]["CommunicateKey"].encode(),
        )
        assert decoded_payload == b'{"Name":"SystemInfo"}'
    finally:
        await client.close()


async def test_rsa_login_accepts_plaintext_json_reply_when_aes_enabled(
    device: FakeDevice,
) -> None:
    device.legacy_login_ret = 124
    device.rsa_private_key = rsa.generate_private_key(public_exponent=65537, key_size=1024)
    device.rsa_data_use_aes = True
    device.rsa_plaintext_msg_ids = [Msg.CONFIG_GET + 1]
    from xmeye import XmeyeClient

    client = XmeyeClient("127.0.0.1", port=device.port, keepalive=False)
    try:
        await client.login()
        reply = await client._conn.request_json(  # noqa: SLF001
            Msg.CONFIG_GET, {"Name": "PlainReply"}
        )

        assert reply["Name"] == "PlainReply"
    finally:
        await client.close()


async def test_rsa_login_decrypts_reply_when_aes_flag_is_false(
    device: FakeDevice,
) -> None:
    device.legacy_login_ret = 124
    device.rsa_private_key = rsa.generate_private_key(public_exponent=65537, key_size=1024)
    device.rsa_encrypted_msg_ids = [Msg.SYSINFO_RSP]
    from xmeye import XmeyeClient

    client = XmeyeClient("127.0.0.1", port=device.port, keepalive=False)
    try:
        await client.login()
        reply = await client._conn.request_json(  # noqa: SLF001
            Msg.SYSINFO, {"Name": "SystemInfo"}
        )

        assert reply["Name"] == "SystemInfo"
    finally:
        await client.close()


async def test_sysinfo_unsupported_can_be_opted_out_of(device: FakeDevice) -> None:
    device.unsupported_sysinfo = {"SystemInfo", "WorkState", "StorageInfo"}
    device.unsupported_commands = {
        (Msg.CONFIG_CHANNELTITLE_GET, "ChannelTitle"): 607,
        (Msg.SYSTEM_FUNCTION, "SystemFunction"): 607,
        (Msg.TIME_QUERY, "OPTimeQuery"): 607,
    }
    from xmeye import XmeyeClient

    client = XmeyeClient("127.0.0.1", port=device.port, keepalive=False)
    try:
        await client.login()

        with pytest.raises(UnsupportedFeature, match="Protocol version not supported"):
            await client.device_info()

        assert (await client.device_info(check=False)).hardware == ""
        assert (await client.work_state(check=False)).channels == []
        assert await client.storage(check=False) == []
        assert await client.channel_titles(check=False) == []
        assert await client.capabilities(check=False) == {}
        assert await client.get_time(check=False) is None
    finally:
        await client.close()


async def test_session_is_adopted_from_response(conn: DvripConnection) -> None:
    await conn.request_json(Msg.LOGIN, login_payload("admin", ""))
    await conn.request_json(Msg.CONFIG_GET, {"Name": "General.Location"})
    # the client must put the received SessionID into subsequent packets
    assert conn.session == 0x51


async def test_sequence_increments_per_request(conn: DvripConnection, device: FakeDevice) -> None:
    await conn.request_json(Msg.LOGIN, login_payload("admin", ""))
    await conn.request_json(Msg.CONFIG_GET, {"Name": "A"})
    await conn.request_json(Msg.CONFIG_GET, {"Name": "B"})
    assert [p.sequence for p in device.received] == [0, 1, 2]


async def test_silent_request_raises_device_silent(
    conn: DvripConnection, device: FakeDevice
) -> None:
    device.silent_for[Msg.CONFIG_GET] = 1
    with pytest.raises(DeviceSilent):
        await conn.request_json(Msg.CONFIG_GET, {"Name": "Detect"}, timeout=0.2)


async def test_timeout_marks_connection_desynced(
    conn: DvripConnection, device: FakeDevice
) -> None:
    """After a timeout the connection cannot be trusted.

    DVRIP has no correlation identifier: a late reply to an abandoned request is
    indistinguishable from the reply to the next one. So the transport does not
    try to sort it out; it raises a flag and the client reconnects.
    """
    assert not conn.desynced
    device.delay_for[Msg.CONFIG_GET] = 0.3
    with pytest.raises(DeviceSilent):
        await conn.request_json(Msg.CONFIG_GET, {"Name": "Slow"}, timeout=0.05)
    assert conn.desynced


async def test_reconnect_clears_desync(conn: DvripConnection, device: FakeDevice) -> None:
    device.silent_for[Msg.CONFIG_GET] = 1
    with pytest.raises(DeviceSilent):
        await conn.request_json(Msg.CONFIG_GET, {"Name": "Nope"}, timeout=0.1)
    assert conn.desynced

    await conn.close()
    await conn.connect()
    assert not conn.desynced
    reply = await conn.request_json(Msg.CONFIG_GET, {"Name": "Works"}, timeout=1.0)
    assert reply["Name"] == "Works"


async def test_media_chunk_starting_with_brace_is_not_parsed_as_json(
    conn: DvripConnection, device: FakeDevice
) -> None:
    """Regression: a keyframe chunk starting with ``{`` must reach the media queue.

    This is exactly where data used to be lost: routing by payload content sent
    roughly every 128th chunk into the JSON parser and the demuxer lost sync.
    """
    await conn.request_json(Msg.LOGIN, login_payload("admin", ""))
    conn.enable_media()
    device.media_payloads = [b"{\x9a\x00\xff" * 4, b"[\x01\x02\x03" * 4]
    await conn.request_json(Msg.CONFIG_GET, {"Name": "StartStream"})

    got = [await conn.next_media(timeout=1.0) for _ in range(2)]
    assert [p.payload for p in got if p] == device.media_payloads


async def test_request_after_close_raises(conn: DvripConnection) -> None:
    await conn.close()
    with pytest.raises(NotConnected):
        await conn.request_json(Msg.KEEPALIVE, {"Name": "KeepAlive"})


async def test_unsolicited_packet_goes_to_handler(device: FakeDevice) -> None:
    events: list[Packet] = []
    connection = DvripConnection(
        host="127.0.0.1", port=device.port, timeout=1.0, on_event=events.append
    )
    await connection.connect()
    try:
        # a packet with someone else's sequence number must satisfy no request
        await connection.request_json(Msg.LOGIN, login_payload("admin", ""))
        writer = connection._writer  # noqa: SLF001 - deliberate, this tests the transport
        assert writer is not None
        connection._dispatch(  # noqa: SLF001
            Packet(0x51, 999, Msg.ALARM_NOTIFY, encode_json_payload({"Name": "AlarmInfo"}))
        )
        assert events and events[0].msgid == Msg.ALARM_NOTIFY
    finally:
        await connection.close()


# ----------------------------------------------------------------------
# Client behaviour on top of the transport
# ----------------------------------------------------------------------


async def test_client_reconnects_after_timeout(device: FakeDevice) -> None:
    """The client must bring the connection back up after the device goes silent."""
    from xmeye import XmeyeClient

    client = XmeyeClient(
        "127.0.0.1", port=device.port, password="", timeout=0.15, keepalive=False
    )
    await client.login()
    try:
        device.silent_for[Msg.CONFIG_GET] = 1
        with pytest.raises(DeviceSilent):
            await client.get_config("Detect")
        assert client.reconnects == 0  # healing is deferred until the next command

        value = await client.get_config("General.Location")
        assert value == {"echo": "General.Location"}
        assert client.reconnects == 1
        assert not client._conn.desynced  # noqa: SLF001
    finally:
        await client.close()


async def test_client_survives_several_silent_sections(device: FakeDevice) -> None:
    """Walking unknown sections must not break the session; the first attempt did."""
    from xmeye import XmeyeClient

    client = XmeyeClient(
        "127.0.0.1", port=device.port, password="", timeout=0.15, keepalive=False
    )
    await client.login()
    try:
        for _ in range(3):
            device.silent_for[Msg.CONFIG_GET] = 1
            with pytest.raises(DeviceSilent):
                await client.get_config("Silent")
            assert await client.get_config("Alive") == {"echo": "Alive"}
        assert client.reconnects == 3
    finally:
        await client.close()


# ----------------------------------------------------------------------
# Media queue teardown
#
# These cover one fault with three faces, found in a user's log: 444,512
# warnings over six days, all saying a media consumer was behind, from sessions
# nothing could reach any more.
# ----------------------------------------------------------------------


def _fill_media(conn: DvripConnection, count: int) -> None:
    """Deliver media packets straight to the dispatcher, as the reader would."""
    for index in range(count):
        conn._dispatch(
            Packet(session=1, sequence=index, msgid=Msg.MONITOR_DATA, payload=b"\x00" * 8)
        )


def test_ending_a_full_stream_does_not_raise() -> None:
    """``put_nowait`` raises on a full queue, which is the state this is reached in.

    ``disable_media`` runs before the socket close in ``_MediaSession.close``,
    so a raise there skipped the close: the connection stayed open, still
    receiving, still dropping, for as long as the process lived.
    """
    conn = DvripConnection(host="127.0.0.1")
    conn.enable_media(maxsize=4)
    _fill_media(conn, 8)
    assert conn.dropped_media, "the queue was meant to overflow"

    conn.disable_media()  # must not raise


def test_disabling_media_stops_the_dispatcher_counting_drops() -> None:
    """A released queue must not go on being filled.

    Leaving it in place meant the reader kept feeding a queue nobody was left to
    empty, counting every packet that arrived afterwards as a consumer that was
    behind — for the life of the connection.
    """
    conn = DvripConnection(host="127.0.0.1")
    conn.enable_media(maxsize=4)
    _fill_media(conn, 8)
    conn.disable_media()

    before = conn.dropped_media
    _fill_media(conn, 100)
    assert conn.dropped_media == before, "packets were still being queued and dropped"


def test_the_end_sentinel_arrives_even_with_no_room() -> None:
    """A waiting consumer has to learn the stream ended, full queue or not.

    Asserted on the queue rather than through a reader task: the thing being
    checked is that the sentinel is *in* there, and a test that spins up a
    consumer to discover it proves the same point while being able to hang
    instead of fail — which it did.
    """
    conn = DvripConnection(host="127.0.0.1")
    conn.enable_media(maxsize=4)
    _fill_media(conn, 8)
    queue = conn._media_queue
    assert queue is not None and queue.full(), "the queue was meant to be full"

    conn.disable_media()

    waiting = [queue.get_nowait() for _ in range(queue.qsize())]
    assert waiting[-1] is None, "the reader would have waited for a packet forever"


async def test_asking_after_the_end_is_not_an_error() -> None:
    """Releasing the queue is how a stream ends, so one more ask is the end."""
    conn = DvripConnection(host="127.0.0.1")
    conn.enable_media(maxsize=4)
    conn.disable_media()
    assert await conn.next_media() is None


async def test_media_before_enabling_is_still_a_mistake() -> None:
    conn = DvripConnection(host="127.0.0.1")
    with pytest.raises(NotConnected):
        await conn.next_media()


def _said(caplog) -> list:
    return [record for record in caplog.records if "behind" in record.message]


def test_dropping_is_reported_at_most_once_an_interval(caplog, monkeypatch) -> None:
    """The log line is throttled by time, not by a count of drops.

    Every hundredth drop sounds sparse until a stuck 20-frames-a-second stream
    runs for six days: 444,512 lines, which is what brought this here.

    On a clock we move ourselves, so the windows are exact rather than whatever
    the test machine happened to take.
    """
    clock = {"now": 1000.0}
    monkeypatch.setattr(protocol.time, "monotonic", lambda: clock["now"])

    conn = DvripConnection(host="127.0.0.1")
    conn.enable_media(maxsize=2)
    with caplog.at_level(logging.WARNING, logger="xmeye.protocol"):
        _fill_media(conn, 5000)
        assert len(_said(caplog)) == 1, "the first drop is the one worth reporting"

        clock["now"] += DROP_REPORT_INTERVAL / 2
        _fill_media(conn, 5000)
        assert len(_said(caplog)) == 1, "still inside the same window"

        clock["now"] += DROP_REPORT_INTERVAL
        _fill_media(conn, 10)

    assert conn.dropped_media > 9000, "drops were meant to happen"
    assert len(_said(caplog)) == 2, "one line per window, not one per hundred drops"


def test_the_first_report_does_not_wait_for_the_host_to_be_up_a_minute(
    caplog, monkeypatch
) -> None:
    """"Nothing said yet" cannot be written as zero.

    ``monotonic`` counts from boot, so on a machine that has just started, zero
    is a time less than an interval ago and the first report — the one worth
    having — was swallowed. Found by CI, whose runners are always freshly
    booted, on a fix whose own tests passed on a laptop with weeks of uptime.
    """
    monkeypatch.setattr(protocol.time, "monotonic", lambda: 0.5)

    conn = DvripConnection(host="127.0.0.1")
    conn.enable_media(maxsize=2)
    with caplog.at_level(logging.WARNING, logger="xmeye.protocol"):
        _fill_media(conn, 20)

    assert _said(caplog), "half a second after boot, the first drop went unreported"
