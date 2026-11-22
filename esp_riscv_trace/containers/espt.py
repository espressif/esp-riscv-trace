# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: Apache-2.0
"""Loader for the OpenOCD ``esp riscv_trace`` ``.esptrace`` file (ESPT container).

File layout produced by ``src/target/espressif/esp_riscv_trace.c`` (little-endian)::

    header  (hdr_size bytes)
        u32 magic "ESPT", u16 version, u16 hdr_size
        RVTS snapshot descriptor   (32 bytes, raw target copy)
        encoder parameters         (28 bytes, raw target copy)
        app ELF SHA-256            (32 bytes, zero when not published)
    records, until END
        u8 type, u8 core, u16 flags, u32 len, then len payload bytes
        CORE_DESC  raw RVTS core descriptor (36 bytes)
        DATA       raw trace buffer of the core named by the last CORE_DESC
        END        u32 status: 0 OK, 1 FIFO not empty at stop

Version 2 streams keep the header and record header, every record has flags 0::

    CORE_DESC  once per core, before any EPOCH
    EPOCH      u32 seq, then the bank bytes, at most the descriptor capacity
    TERMINAL   core 0xFF, u32 status, u32 count, then one entry per CORE_DESC of
               u8 core_id, u8 state, u8 error, u8 reserved, u32 last_seq

Per core the EPOCH sequence starts at 1 and increases by one modulo 2^32.
TERMINAL is the last record. A file without it is unterminated, and a partial final record is dropped
when its declared length fits its type.
"""

from __future__ import annotations

import enum
import mmap
import os
import struct
from pathlib import Path

from ..snapshot import abi
from .base import Capture, ContainerError, Epoch, StreamCore, StreamStatus, TerminalCore, TraceBuffer

MAGIC = b"ESPT"
VERSION = 1
VERSION_STREAM = 2

PREAMBLE = struct.Struct("<4sHH")
RECORD_HEADER = struct.Struct("<BBHI")

OFF_SNAPSHOT = PREAMBLE.size
OFF_PARAMS = OFF_SNAPSHOT + abi.SNAPSHOT_DESC_SIZE
OFF_SHA256 = OFF_PARAMS + abi.ENCODER_PARAMS_SIZE
SHA256_SIZE = 32
HDR_SIZE = OFF_SHA256 + SHA256_SIZE

REC_CORE_DESC = 1
REC_DATA = 2
REC_END = 3
REC_EPOCH = 4
REC_TERMINAL = 5
REC_NO_CORE = 0xFF

EPOCH_SEQ = struct.Struct("<I")
SEQ_MODULUS = 1 << 32
TERMINAL = struct.Struct("<II")
TERMINAL_CORE = struct.Struct("<BBBBI")
# TERMINAL state and error of a core whose final state OpenOCD did not read
TERMINAL_UNKNOWN = 0xFF

END_OK = 0
END_FIFO_NOT_EMPTY = 1


class TerminalStatus(enum.IntEnum):
    STOP = 0
    PANIC = 1
    TARGET_ERROR = 2
    RESET = 3
    TAG_MISMATCH = 4
    PROTOCOL = 5


class RvocState(enum.IntEnum):
    IDLE = 0
    STREAMING = 1
    LOOPING = 2
    STOPPED = 3
    ERROR = 4


class RvocError(enum.IntEnum):
    NONE = 0
    FIFO_OVF = 1
    HEAD_INVALID = 2
    FIFO_TIMEOUT = 3
    BANK_LOST = 4


def sniff(head_bytes: bytes) -> bool:
    """Return True when ``head_bytes`` starts with the ESPT magic."""
    return head_bytes.startswith(MAGIC)


class _TruncatedRecord(ContainerError):
    """The file ends inside the record header or payload."""

    def __init__(self, message: str, header: tuple[int, int, int, int] | None = None) -> None:
        super().__init__(message)
        # Type, core, flags and length of a record cut in its payload
        self.header = header


def _read_record(p: Path, data: mmap.mmap, off: int) -> tuple[int, int, int, bytes, int]:
    """Return type, core, flags, payload and next offset of the record at ``off``."""
    if len(data) - off < RECORD_HEADER.size:
        raise _TruncatedRecord(f"{p} truncated in a record header at offset {off}")
    header = RECORD_HEADER.unpack_from(data, off)
    rtype, core, flags, length = header
    payload_off = off + RECORD_HEADER.size
    payload = data[payload_off : payload_off + length]
    if len(payload) != length:
        raise _TruncatedRecord(f"{p} record type {rtype} at offset {off} is truncated", header)
    return rtype, core, flags, payload, payload_off + length


def _parse_core_desc(p: Path, core: int, payload: bytes) -> abi.CoreDesc:
    """Parse a CORE_DESC payload and check it names the record's core."""
    try:
        desc = abi.CoreDesc.parse(payload)
    except abi.AbiError as e:
        raise ContainerError(f"{p} core {core} descriptor invalid. {e}") from e
    if desc.core_id != core:
        raise ContainerError(f"{p} CORE_DESC record core {core} holds core_id {desc.core_id}")
    return desc


def _load_buffers(p: Path, data: mmap.mmap, off: int, params: abi.EncoderParams) -> tuple[list[TraceBuffer], int]:
    """Read version 1 records into one buffer per core and the END status."""
    buffers: list[TraceBuffer] = []
    core_desc = None
    end_status = None
    while off < len(data):
        if end_status is not None:
            raise ContainerError(f"{p} has data after the END record at offset {off}")
        rtype, core, _flags, payload, off = _read_record(p, data, off)
        length = len(payload)

        if rtype == REC_CORE_DESC:
            core_desc = _parse_core_desc(p, core, payload)
        elif rtype == REC_DATA:
            if core_desc is None or core_desc.core_id != core:
                raise ContainerError(f"{p} DATA record for core {core} has no matching CORE_DESC")
            if length != core_desc.capacity:
                raise ContainerError(
                    f"{p} core {core} DATA is {length} bytes, descriptor capacity is {core_desc.capacity}"
                )
            buffers.append(TraceBuffer.from_record(core_desc, payload, params, None))
            core_desc = None
        elif rtype == REC_END:
            if length != struct.calcsize("<I"):
                raise ContainerError(f"{p} END record has {length} bytes, expected 4")
            (end_status,) = struct.unpack("<I", payload)
        else:
            raise ContainerError(f"{p} has unknown record type {rtype} at offset {off - length}")

    if end_status is None:
        raise ContainerError(f"{p} has no END record, the file is truncated")
    if end_status not in (END_OK, END_FIFO_NOT_EMPTY):
        raise ContainerError(f"{p} capture ended with status {end_status}")
    return buffers, end_status


def _parse_terminal(
    p: Path, off: int, payload: bytes, last_epoch: dict[int, int]
) -> tuple[int, tuple[TerminalCore, ...]]:
    """Return the status and core entries of a TERMINAL payload, one per core of ``last_epoch`` and matching it."""
    if len(payload) < TERMINAL.size:
        raise ContainerError(f"{p} TERMINAL at offset {off} has {len(payload)} bytes, need at least {TERMINAL.size}")
    status, count = TERMINAL.unpack_from(payload)
    if len(payload) != TERMINAL.size + count * TERMINAL_CORE.size:
        raise ContainerError(f"{p} TERMINAL at offset {off} has {len(payload)} bytes for {count} entries")
    cores: dict[int, TerminalCore] = {}
    for core_id, state, error, _reserved, last_seq in TERMINAL_CORE.iter_unpack(payload[TERMINAL.size :]):
        if core_id not in last_epoch or core_id in cores:
            raise ContainerError(f"{p} TERMINAL at offset {off} has an unknown or repeated entry for core {core_id}")
        if last_seq != last_epoch[core_id]:
            raise ContainerError(
                f"{p} TERMINAL gives core {core_id} last EPOCH {last_seq}, the file has {last_epoch[core_id]}"
            )
        cores[core_id] = TerminalCore(core_id, state, error, last_seq)
    missing = [core_id for core_id in last_epoch if core_id not in cores]
    if missing:
        raise ContainerError(f"{p} TERMINAL at offset {off} has no entry for core {missing[0]}")
    return status, tuple(cores.values())


def _record_limit(rtype: int, core: int, cores: dict[int, StreamCore]) -> int:
    """Return the most payload bytes a valid version 2 record of ``rtype`` for ``core`` holds, 0 when none is valid."""
    if rtype == REC_CORE_DESC:
        return abi.CORE_DESC_SIZE
    if rtype == REC_EPOCH and core in cores:
        return EPOCH_SEQ.size + cores[core].desc.capacity
    if rtype == REC_TERMINAL:
        return TERMINAL.size + len(cores) * TERMINAL_CORE.size
    return 0


def _load_stream(
    p: Path, data: mmap.mmap, off: int, params: abi.EncoderParams
) -> tuple[list[StreamCore], list[Epoch], StreamStatus]:
    """Read version 2 records into the described cores, the epochs of every core in file order and the stream status."""
    cores: dict[int, StreamCore] = {}
    # Last EPOCH of each core, 0 when none
    last_epoch: dict[int, int] = {}
    epochs: list[Epoch] = []
    status = None
    terminal_cores: tuple[TerminalCore, ...] = ()
    truncated_tail = None
    while off < len(data):
        if status is not None:
            raise ContainerError(f"{p} has data after the TERMINAL record at offset {off}")
        rec_off = off
        try:
            rtype, core, flags, payload, off = _read_record(p, data, off)
        except _TruncatedRecord as cut:
            if cut.header is not None:
                rtype, core, _flags, length = cut.header
                limit = _record_limit(rtype, core, cores)
                if length > limit:
                    raise ContainerError(
                        f"{p} record type {rtype} at offset {rec_off} declares {length} bytes, "
                        f"a valid one holds at most {limit}"
                    ) from None
            truncated_tail = (rec_off, len(data) - rec_off)
            break
        if flags:
            raise ContainerError(f"{p} record type {rtype} at offset {rec_off} has flags {flags:#x}, expected 0")

        if rtype == REC_CORE_DESC:
            if epochs:
                raise ContainerError(f"{p} CORE_DESC for core {core} at offset {rec_off} follows an EPOCH")
            if core in cores:
                raise ContainerError(f"{p} has a second CORE_DESC for core {core} at offset {rec_off}")
            cores[core] = StreamCore(_parse_core_desc(p, core, payload), params)
            last_epoch[core] = 0
        elif rtype == REC_EPOCH:
            stream_core = cores.get(core)
            if stream_core is None:
                raise ContainerError(f"{p} EPOCH for core {core} at offset {rec_off} has no CORE_DESC")
            if len(payload) < EPOCH_SEQ.size:
                raise ContainerError(
                    f"{p} EPOCH at offset {rec_off} has {len(payload)} bytes, need at least {EPOCH_SEQ.size}"
                )
            (seq,) = EPOCH_SEQ.unpack_from(payload)
            prev = last_epoch[core]
            if seq != (prev + 1) % SEQ_MODULUS:
                raise ContainerError(f"{p} core {core} EPOCH {seq} at offset {rec_off} does not follow {prev}")
            size = len(payload) - EPOCH_SEQ.size
            capacity = stream_core.desc.capacity
            if size > capacity:
                raise ContainerError(
                    f"{p} core {core} EPOCH {seq} at offset {rec_off} has {size} bytes, capacity is {capacity}"
                )
            last_epoch[core] = seq
            epochs.append(Epoch(stream_core, seq, payload[EPOCH_SEQ.size :]))
        elif rtype == REC_TERMINAL:
            if core != REC_NO_CORE:
                raise ContainerError(f"{p} TERMINAL at offset {rec_off} names core {core}, expected {REC_NO_CORE:#x}")
            status, terminal_cores = _parse_terminal(p, rec_off, payload, last_epoch)
        else:
            raise ContainerError(f"{p} has unknown record type {rtype} at offset {rec_off}")
    return list(cores.values()), epochs, StreamStatus(status, terminal_cores, truncated_tail)


def load(path: str | Path) -> Capture:
    p = Path(path)
    with p.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size < HDR_SIZE:
            raise ContainerError(f"{p} is only {size} bytes, need at least {HDR_SIZE} for the ESPT header")
        # Mapped so the file does not stay in memory next to the bank bytes copied out of it
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return _parse(p, data)


def _parse(p: Path, data: mmap.mmap) -> Capture:
    magic, version, hdr_size = PREAMBLE.unpack_from(data, 0)
    if magic != MAGIC:
        raise ContainerError(f"{p} does not start with the ESPT magic")
    if version not in (VERSION, VERSION_STREAM):
        raise ContainerError(f"{p} has ESPT version {version}, this decoder supports {VERSION} and {VERSION_STREAM}")
    if hdr_size < HDR_SIZE or hdr_size > len(data):
        raise ContainerError(f"{p} has invalid ESPT header size {hdr_size}")

    try:
        snap = abi.SnapshotDesc.parse(data[OFF_SNAPSHOT:OFF_PARAMS])
        params = abi.EncoderParams.parse(data[OFF_PARAMS:OFF_SHA256])
    except abi.AbiError as e:
        raise ContainerError(f"{p} has an invalid ESPT header. {e}") from e

    sha_bytes = None
    if snap.app_elf_sha256_size == SHA256_SIZE:
        sha_bytes = bytes(data[OFF_SHA256:HDR_SIZE])

    buffers: list[TraceBuffer] = []
    stream_cores: list[StreamCore] = []
    epochs: list[Epoch] = []
    fifo_emptied = None
    stream = None
    if version == VERSION:
        buffers, end_status = _load_buffers(p, data, hdr_size, params)
        fifo_emptied = end_status == END_OK
    else:
        stream_cores, epochs, stream = _load_stream(p, data, hdr_size, params)

    return Capture(
        source="espt",
        source_path=p,
        abi_major=snap.abi_major,
        abi_minor=snap.abi_minor,
        capture_reason=snap.capture_reason,
        write_seq=snap.write_seq,
        target_id=snap.target_id,
        chip_revision=snap.chip_revision,
        app_elf_sha256=sha_bytes,
        cores=tuple(buffers),
        fifo_emptied=fifo_emptied,
        stream_cores=tuple(stream_cores),
        epochs=tuple(epochs),
        stream=stream,
    )


__all__ = [
    "MAGIC",
    "SEQ_MODULUS",
    "TERMINAL_UNKNOWN",
    "VERSION",
    "VERSION_STREAM",
    "RvocError",
    "RvocState",
    "TerminalStatus",
    "load",
    "sniff",
]
