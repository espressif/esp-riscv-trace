# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: Apache-2.0
"""ESPT and coredump container loading and format detection."""

from __future__ import annotations

import struct
from collections.abc import Callable
from pathlib import Path

import pytest
from helpers import (
    BASE,
    C5_ELF,
    C5_STOP,
    TESTS,
    pack_core_desc,
    pack_encoder_params,
    pack_packet,
    pack_snapshot_desc,
    pack_sync_payload,
    run_main,
)

from esp_riscv_trace import cli, containers, open_capture, session
from esp_riscv_trace.containers import ContainerError, coredump, espt
from esp_riscv_trace.containers.base import StreamStatus, TerminalCore
from esp_riscv_trace.decoder.params import resolve_profile
from esp_riscv_trace.decoder.reconstruct import GapReason
from esp_riscv_trace.ir.events import TraceEvent, TraceGap, TraceSync
from esp_riscv_trace.snapshot import abi

C5_COREDUMP = TESTS / "esp32c5" / "coredump.elf"

_SHA = bytes(range(32, 64))
_CAPACITY = 16


def _record(rtype: int, core: int, payload: bytes, *, length: int | None = None) -> bytes:
    size = len(payload) if length is None else length
    return espt.RECORD_HEADER.pack(rtype, core, 0, size) + payload


def _core(core: int = 0, **overrides) -> bytes:
    return _record(espt.REC_CORE_DESC, core, pack_core_desc(core_id=core, **overrides))


def _data(core: int = 0, size: int = _CAPACITY) -> bytes:
    return _record(espt.REC_DATA, core, bytes(range(1, size + 1)))


def _end(status: int = espt.END_OK) -> bytes:
    return _record(espt.REC_END, espt.REC_NO_CORE, struct.pack("<I", status))


def _espt(
    *records: bytes,
    magic: bytes = espt.MAGIC,
    version: int = espt.VERSION,
    hdr_size: int = espt.HDR_SIZE,
    snapshot: bytes | None = None,
    params: bytes | None = None,
    extra_header: bytes = b"",
) -> bytes:
    header = espt.PREAMBLE.pack(magic, version, hdr_size)
    header += pack_snapshot_desc() if snapshot is None else snapshot
    header += pack_encoder_params() if params is None else params
    return header + _SHA + extra_header + b"".join(records)


def _write(tmp_path: Path, data: bytes, name: str = "capture.esptrace") -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_espt_single_core(tmp_path: Path) -> None:
    capture = espt.load(_write(tmp_path, _espt(_core(), _data(), _end())))
    assert capture.source == "espt"
    assert capture.abi_major == abi.ABI_MAJOR
    assert capture.write_seq == 8
    assert capture.target_id == 0x0017
    assert capture.chip_revision == 0x0065
    assert capture.capture_reason == abi.CaptureReason.EXPLICIT_STOP
    assert capture.app_elf_sha256 == _SHA
    assert capture.fifo_emptied is True
    (buf,) = capture.cores
    assert buf.raw == bytes(range(1, _CAPACITY + 1))
    assert buf.capacity == _CAPACITY
    assert buf.head_offset == 4
    assert buf.wrap_state == abi.WrapState.UNKNOWN
    assert buf.segment_index is None
    assert buf.encoder_params == abi.EncoderParams.parse(pack_encoder_params())


def test_espt_two_cores_and_extended_header(tmp_path: Path) -> None:
    data = _espt(
        _core(0),
        _data(0),
        _core(1),
        _data(1),
        _end(),
        hdr_size=espt.HDR_SIZE + 4,
        extra_header=bytes(4),
    )
    capture = espt.load(_write(tmp_path, data))
    assert [c.core_id for c in capture.cores] == [0, 1]


def test_espt_without_sha(tmp_path: Path) -> None:
    snapshot = pack_snapshot_desc(app_elf_sha256_addr=0, app_elf_sha256_size=0)
    capture = espt.load(_write(tmp_path, _espt(_core(), _data(), _end(), snapshot=snapshot)))
    assert capture.app_elf_sha256 is None


def test_espt_fifo_not_empty_at_stop(tmp_path: Path) -> None:
    capture = espt.load(_write(tmp_path, _espt(_core(), _data(), _end(espt.END_FIFO_NOT_EMPTY))))
    assert capture.fifo_emptied is False


def test_espt_real_capture() -> None:
    capture = espt.load(C5_STOP)
    assert capture.fifo_emptied is True
    assert len(capture.cores) == 1


_ESPT_ERRORS: list[tuple[str, Callable[[], bytes], str]] = [
    ("short_file", lambda: b"ESPT", "need at least 100 for the ESPT header"),
    ("bad_magic", lambda: _espt(_end(), magic=b"ESPX"), "does not start with the ESPT magic"),
    ("version", lambda: _espt(_end(), version=3), "has ESPT version 3, this decoder supports 1 and 2"),
    ("hdr_size_small", lambda: _espt(_end(), hdr_size=espt.HDR_SIZE - 1), "invalid ESPT header size 99"),
    ("hdr_size_large", lambda: _espt(_end(), hdr_size=4096), "invalid ESPT header size 4096"),
    ("bad_snapshot", lambda: _espt(_end(), snapshot=pack_snapshot_desc(magic=0)), "invalid ESPT header. bad magic"),
    ("bad_params", lambda: _espt(_end(), params=pack_encoder_params(params_version=9)), "params_version 9"),
    ("record_header", lambda: _espt(_core(), _data(), b"\x03\xff"), "truncated in a record header"),
    ("record_payload", lambda: _espt(_core(), _record(espt.REC_DATA, 0, bytes(4), length=16)), "is truncated"),
    ("unknown_type", lambda: _espt(_record(9, 0, b""), _end()), "unknown record type 9"),
    ("bad_core_desc", lambda: _espt(_core(reserved=1), _data(), _end()), "core 0 descriptor invalid"),
    (
        "core_mismatch",
        lambda: _espt(_record(1, 1, pack_core_desc()), _end()),
        "CORE_DESC record core 1 holds core_id 0",
    ),
    ("data_first", lambda: _espt(_data(), _end()), "DATA record for core 0 has no matching CORE_DESC"),
    ("data_other_core", lambda: _espt(_core(0), _data(1), _end()), "DATA record for core 1 has no matching"),
    ("data_twice", lambda: _espt(_core(), _data(), _data(), _end()), "has no matching CORE_DESC"),
    ("data_length", lambda: _espt(_core(), _data(size=8), _end()), "DATA is 8 bytes, descriptor capacity is 16"),
    ("no_end", lambda: _espt(_core(), _data()), "has no END record"),
    ("end_length", lambda: _espt(_core(), _data(), _record(3, 0xFF, b"\x00\x00")), "END record has 2 bytes"),
    ("end_status", lambda: _espt(_core(), _data(), _end(2)), "capture ended with status 2"),
    ("after_end", lambda: _espt(_core(), _data(), _end(), _end()), "data after the END record"),
    ("duplicate_core", lambda: _espt(_core(), _data(), _core(), _data(), _end()), "duplicate core_id 0"),
]


@pytest.mark.parametrize(("build", "fragment"), [e[1:] for e in _ESPT_ERRORS], ids=[e[0] for e in _ESPT_ERRORS])
def test_espt_rejects(tmp_path: Path, build: Callable[[], bytes], fragment: str) -> None:
    with pytest.raises(ContainerError, match=fragment):
        espt.load(_write(tmp_path, build()))


def _epoch(seq: int, core: int = 0, raw: bytes = b"") -> bytes:
    return _record(espt.REC_EPOCH, core, espt.EPOCH_SEQ.pack(seq) + raw)


def _terminal(status: int = espt.TerminalStatus.STOP, *entries: tuple[int, int, int, int]) -> bytes:
    """TERMINAL record with ``(core_id, state, error, last_seq)`` entries."""
    payload = espt.TERMINAL.pack(status, len(entries))
    payload += b"".join(espt.TERMINAL_CORE.pack(core, state, error, 0, seq) for core, state, error, seq in entries)
    return _record(espt.REC_TERMINAL, espt.REC_NO_CORE, payload)


def _stream(*records: bytes) -> bytes:
    return _espt(*records, version=espt.VERSION_STREAM)


def test_stream_epochs_in_file_order(tmp_path: Path) -> None:
    data = _stream(
        _core(0),
        _core(1),
        _epoch(1, 0, b"\x01\x02\x03\x04"),
        _epoch(1, 1, b"\x05\x06"),
        _epoch(2, 1),
        _epoch(2, 0, b"\x07"),
    )
    capture = espt.load(_write(tmp_path, data))
    assert capture.source == "espt"
    assert capture.app_elf_sha256 == _SHA
    assert capture.cores == ()
    assert capture.fifo_emptied is None
    assert [c.core_id for c in capture.stream_cores] == [0, 1]
    got = [(e.core_id, e.seq, e.raw) for e in capture.epochs]
    assert got == [(0, 1, b"\x01\x02\x03\x04"), (1, 1, b"\x05\x06"), (1, 2, b""), (0, 2, b"\x07")]
    assert capture.epochs[0].core.desc == abi.CoreDesc.parse(pack_core_desc(core_id=0))


def test_stream_sequence_wraps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert espt.SEQ_MODULUS == 1 << 32
    monkeypatch.setattr(espt, "SEQ_MODULUS", 3)
    data = _stream(_core(), _epoch(1), _epoch(2), _epoch(0), _epoch(1))
    assert [e.seq for e in espt.load(_write(tmp_path, data)).epochs] == [1, 2, 0, 1]


def test_stream_per_core_terminal(tmp_path: Path) -> None:
    data = _stream(
        _core(0),
        _core(1),
        _epoch(1, 0),
        _epoch(2, 0),
        _epoch(1, 1),
        _terminal(
            espt.TerminalStatus.PANIC,
            (0, espt.RvocState.STOPPED, espt.RvocError.NONE, 2),
            (1, espt.RvocState.ERROR, espt.RvocError.BANK_LOST, 1),
        ),
    )
    capture = espt.load(_write(tmp_path, data))
    assert [(e.core_id, e.seq) for e in capture.epochs] == [(0, 1), (0, 2), (1, 1)]
    assert capture.stream == StreamStatus(
        status=espt.TerminalStatus.PANIC,
        terminal_cores=(TerminalCore(0, 3, 0, 2), TerminalCore(1, 4, 4, 1)),
    )


def test_stream_terminal_without_epochs(tmp_path: Path) -> None:
    capture = espt.load(_write(tmp_path, _stream(_core(), _terminal(espt.TerminalStatus.RESET, (0, 0xFF, 0xFF, 0)))))
    assert capture.stream == StreamStatus(status=3, terminal_cores=(TerminalCore(0, 0xFF, 0xFF, 0),))
    assert [c.core_id for c in capture.stream_cores] == [0]


def test_stream_unterminated(tmp_path: Path) -> None:
    capture = espt.load(_write(tmp_path, _stream(_core(), _epoch(1))))
    assert capture.stream == StreamStatus()


# Offset after the header, a CORE_DESC and an empty EPOCH
_TAIL = espt.HDR_SIZE + len(_core()) + len(_epoch(1))


@pytest.mark.parametrize(
    ("tail", "size"),
    [
        pytest.param(b"\x04\x00\x00", 3, id="header"),
        pytest.param(_record(espt.REC_EPOCH, 0, bytes(6), length=16), 14, id="payload"),
        pytest.param(_terminal()[:-1], 15, id="terminal"),
    ],
)
def test_stream_drops_a_truncated_tail(tmp_path: Path, tail: bytes, size: int) -> None:
    capture = espt.load(_write(tmp_path, _stream(_core(), _epoch(1), tail)))
    assert [e.seq for e in capture.epochs] == [1]
    assert capture.stream == StreamStatus(truncated_tail=(_TAIL, size))


def test_stream_without_epochs(tmp_path: Path) -> None:
    capture = espt.load(_write(tmp_path, _stream(_core())))
    assert capture.epochs == ()
    (core,) = capture.stream_cores
    assert core.desc == abi.CoreDesc.parse(pack_core_desc(core_id=0))
    assert core.encoder_params == abi.EncoderParams.parse(pack_encoder_params())


_STREAM_ERRORS: list[tuple[str, Callable[[], bytes], str]] = [
    ("epoch_first", lambda: _stream(_epoch(1)), "EPOCH for core 0 at offset 100 has no CORE_DESC"),
    ("epoch_other_core", lambda: _stream(_core(0), _epoch(1, 1)), "EPOCH for core 1 at offset 144 has no CORE_DESC"),
    ("desc_after_epoch", lambda: _stream(_core(0), _epoch(1), _core(1)), "CORE_DESC for core 1 at offset 156 follows"),
    ("desc_twice", lambda: _stream(_core(), _core()), "second CORE_DESC for core 0 at offset 144"),
    ("bad_core_desc", lambda: _stream(_core(reserved=1)), "core 0 descriptor invalid"),
    ("epoch_short", lambda: _stream(_core(), _record(espt.REC_EPOCH, 0, b"\x01\x00")), "has 2 bytes, need at least 4"),
    ("seq_gap", lambda: _stream(_core(), _epoch(1), _epoch(3)), "core 0 EPOCH 3 at offset 156 does not follow 1"),
    ("seq_repeat", lambda: _stream(_core(), _epoch(1), _epoch(1)), "EPOCH 1 at offset 156 does not follow 1"),
    ("seq_first", lambda: _stream(_core(), _epoch(2)), "core 0 EPOCH 2 at offset 144 does not follow 0"),
    ("unknown_type", lambda: _stream(_record(6, 0xFF, bytes(8))), "unknown record type 6 at offset 100"),
    ("after_terminal", lambda: _stream(_core(), _terminal(0, (0, 0, 0, 0)), _epoch(1)), "data after the TERMINAL"),
    ("terminal_twice", lambda: _stream(_terminal(), _terminal()), "data after the TERMINAL record at offset 116"),
    ("tail_after_terminal", lambda: _stream(_terminal(), b"\x04"), "data after the TERMINAL record"),
    ("terminal_core", lambda: _stream(_record(espt.REC_TERMINAL, 0, bytes(8))), "names core 0, expected 0xff"),
    ("terminal_short", lambda: _stream(_record(espt.REC_TERMINAL, 0xFF, bytes(4))), "has 4 bytes, need at least 8"),
    (
        "terminal_count",
        lambda: _stream(_record(espt.REC_TERMINAL, 0xFF, espt.TERMINAL.pack(0, 1))),
        "has 8 bytes for 1 entries",
    ),
    ("terminal_unknown", lambda: _stream(_core(), _terminal(0, (1, 0, 0, 0))), "unknown or repeated entry for core 1"),
    (
        "terminal_repeat",
        lambda: _stream(_core(), _terminal(0, (0, 0, 0, 0), (0, 0, 0, 0))),
        "unknown or repeated entry for core 0",
    ),
    (
        "terminal_missing",
        lambda: _stream(_core(0), _core(1), _terminal(0, (0, 0, 0, 0))),
        "TERMINAL at offset 188 has no entry for core 1",
    ),
    (
        "terminal_last_seq",
        lambda: _stream(_core(), _epoch(1), _terminal(0, (0, 0, 0, 3))),
        "gives core 0 last EPOCH 3, the file has 1",
    ),
    ("flags", lambda: _stream(espt.RECORD_HEADER.pack(espt.REC_CORE_DESC, 0, 1, 0)), "has flags 0x1, expected 0"),
    ("data", lambda: _stream(_core(), _data()), "unknown record type 2 at offset 144"),
    ("end", lambda: _stream(_end()), "unknown record type 3 at offset 100"),
]


@pytest.mark.parametrize(("build", "fragment"), [e[1:] for e in _STREAM_ERRORS], ids=[e[0] for e in _STREAM_ERRORS])
def test_stream_rejects(tmp_path: Path, build: Callable[[], bytes], fragment: str) -> None:
    with pytest.raises(ContainerError, match=fragment):
        espt.load(_write(tmp_path, build()))


_STREAM_PARAMS = pack_encoder_params(privilege_width_p=1, ecause_width_p=6)
_STREAM_PROFILE = resolve_profile("esp32c5", abi.EncoderParams.parse(_STREAM_PARAMS))
# Second packet of a bank cut after 3 of its 8 bytes
_CUT_PACKET = bytes([8, 2, 0])


def _bank(pc: int, tail: bytes = b"") -> bytes:
    """Bank bytes as the encoder writes them after a restart, an anchor then a sync at ``pc``."""
    return bytes(14) + pack_packet(1, pack_sync_payload(pc, _STREAM_PROFILE)) + tail


def _stream_core(core: int = 0) -> bytes:
    """CORE_DESC of a core whose banks hold a ``_bank``."""
    return _core(core, capacity=4096)


def _decodable_stream(tmp_path: Path, *records: bytes) -> Path:
    return _write(tmp_path, _espt(*records, version=espt.VERSION_STREAM, params=_STREAM_PARAMS))


def _decode_stream(tmp_path: Path, *records: bytes) -> dict[int, list[TraceEvent]]:
    with session.open_session(_decodable_stream(tmp_path, *records), warn=lambda _msg: None) as sess:
        return {view.core_id: list(view.events()) for view in session.iter_cores(sess, None)}


def _summary(events: list[TraceEvent]) -> list[str]:
    """Sync offsets from ``BASE`` and gap reasons in order."""
    return [
        f"sync {e.pc - BASE}" if isinstance(e, TraceSync) else e.reason
        for e in events
        if isinstance(e, TraceSync | TraceGap)
    ]


def test_stream_decodes_each_epoch_with_a_fresh_walker(tmp_path: Path) -> None:
    events = _decode_stream(
        tmp_path,
        _stream_core(0),
        _stream_core(1),
        _epoch(1, 0, _bank(BASE)),
        _epoch(1, 1, _bank(BASE + 4)),
        _epoch(2, 1, _bank(BASE + 12)),
        _epoch(2, 0, _bank(BASE + 8)),
    )
    # Every bank restarts at packet index 1, so framing carried across epochs would report an index jump
    assert _summary(events[0]) == ["sync 0", GapReason.EPOCH_BOUNDARY, "sync 8"]
    assert _summary(events[1]) == ["sync 4", GapReason.EPOCH_BOUNDARY, "sync 12"]
    (boundary,) = [e for e in events[0] if isinstance(e, TraceGap)]
    assert boundary.detail == "epoch 2 starts"


def test_stream_reports_a_cut_packet_in_its_epoch(tmp_path: Path) -> None:
    events = _decode_stream(
        tmp_path, _stream_core(), _epoch(1, raw=_bank(BASE, _CUT_PACKET)), _epoch(2), _epoch(3, raw=_bank(BASE + 8))
    )
    eb = GapReason.EPOCH_BOUNDARY
    assert _summary(events[0]) == ["sync 0", GapReason.PARTIAL_FRAME, eb, eb, "sync 8"]
    cut = events[0][1]
    assert isinstance(cut, TraceGap)
    assert cut.provenance is not None
    assert cut.provenance.stream_offset == len(_bank(BASE))
    assert events[0][2] == TraceGap(reason=GapReason.EPOCH_BOUNDARY, detail="epoch 2 starts", provenance=None)


def test_stream_offsets_run_on_across_epochs(tmp_path: Path) -> None:
    events = _decode_stream(
        tmp_path, _stream_core(), _epoch(1, raw=_bank(BASE)), _epoch(2), _epoch(3, raw=_bank(BASE + 8))
    )
    syncs = [e.provenance for e in events[0] if isinstance(e, TraceSync)]
    assert [(p.stream_offset, p.packet_index) for p in syncs if p is not None] == [(14, 1), (len(_bank(BASE)) + 14, 1)]


def test_stream_debug_dumps_each_epoch_at_its_offset(tmp_path: Path) -> None:
    bank = _bank(BASE)
    path = _decodable_stream(tmp_path, _stream_core(), _epoch(1, raw=bank), _epoch(2), _epoch(3, raw=_bank(BASE + 8)))
    lines = run_main("decode", path, "--debug").stdout.splitlines()
    assert f"# raw_buffer       core=0  bytes={2 * len(bank)}" in lines
    assert f"# epoch            seq=1  off=0  bytes={len(bank)}" in lines
    assert f"# epoch            seq=3  off={len(bank)}  bytes={len(bank)}" in lines
    assert any(line.startswith(f"# {len(bank):08x}  00 00") for line in lines)
    assert any(f"[frame seg=0 off={len(bank) + 14} idx=1]" in line for line in lines)


def test_stream_warns_about_end_and_tail(tmp_path: Path) -> None:
    path = _decodable_stream(tmp_path, _core(), _epoch(1), _record(espt.REC_EPOCH, 0, b"", length=8))
    warnings: list[str] = []
    with session.open_session(path, warn=warnings.append):
        pass
    assert warnings == [
        "dropped a truncated record of 8 bytes at offset 156",
        "the stream has no TERMINAL record, the capture did not end cleanly",
    ]


@pytest.mark.parametrize(
    ("state", "error", "warning"),
    [
        pytest.param(
            espt.TERMINAL_UNKNOWN,
            espt.TERMINAL_UNKNOWN,
            "OpenOCD did not read the final state of core 1, the end of its trace may be missing",
            id="unknown",
        ),
        pytest.param(
            espt.RvocState.ERROR,
            espt.RvocError.BANK_LOST,
            "core 1 ended in state error with error bank_lost, part of its trace may be missing",
            id="error",
        ),
    ],
)
def test_stream_stop_warns_about_a_core_that_did_not_stop_cleanly(
    tmp_path: Path, state: int, error: int, warning: str
) -> None:
    clean = (0, espt.RvocState.STOPPED, espt.RvocError.NONE, 1)
    terminal = _terminal(espt.TerminalStatus.STOP, clean, (1, state, error, 1))
    path = _decodable_stream(tmp_path, _core(0), _core(1), _epoch(1, 0), _epoch(1, 1), terminal)
    warnings: list[str] = []
    with session.open_session(path, warn=warnings.append):
        pass
    assert warnings == [warning]


@pytest.mark.parametrize("command", ["decode", "stats"])
def test_stream_end_in_output(tmp_path: Path, command: str) -> None:
    path = _write(
        tmp_path,
        _espt(
            _stream_core(),
            _epoch(1, raw=_bank(BASE)),
            _terminal(espt.TerminalStatus.PANIC, (0, espt.RvocState.STOPPED, espt.RvocError.BANK_LOST, 1)),
            version=espt.VERSION_STREAM,
            params=_STREAM_PARAMS,
            snapshot=pack_snapshot_desc(app_elf_sha256_addr=0, app_elf_sha256_size=0),
        ),
    )
    p = run_main(command, path, "--elf", C5_ELF)
    assert "# stream            end=panic  state=stopped  error=bank_lost\n" in p.stdout
    assert "the capture ended with panic" in p.stderr


def test_stream_unterminated_in_output(tmp_path: Path) -> None:
    p = run_main("decode", _decodable_stream(tmp_path, _stream_core(), _epoch(1, raw=_bank(BASE))))
    assert "# stream            end=unterminated\n" in p.stdout
    assert "no TERMINAL record" in p.stderr


def test_stream_core_holds_every_epoch(tmp_path: Path) -> None:
    path = _decodable_stream(tmp_path, _core(), _epoch(1, raw=b"\x01\x02"), _epoch(2), _epoch(3, raw=b"\x03"))
    with session.open_session(path, warn=lambda _msg: None) as sess:
        (view,) = session.iter_cores(sess, None)
    assert view.core is None
    assert view.note.capacity == view.note.head_offset == 3
    assert view.note.memory_mode == abi.enum_name(abi.MemoryMode, int(abi.MemoryMode.LINEAR))
    got = [(seq, None if linear is None else linear.data) for seq, linear in view.epochs]
    assert got == [(1, b"\x01\x02"), (2, None), (3, b"\x03")]


# Core 0 wrote no EPOCH and core 1 only an empty one
_IDLE_CORES = (
    _core(0),
    _core(1),
    _epoch(1, 1),
    _terminal(
        espt.TerminalStatus.STOP,
        (0, espt.RvocState.STOPPED, espt.RvocError.NONE, 0),
        (1, espt.RvocState.STOPPED, espt.RvocError.NONE, 1),
    ),
)


def test_stream_keeps_cores_without_trace_bytes(tmp_path: Path) -> None:
    with open_capture(_decodable_stream(tmp_path, *_IDLE_CORES)) as capture:
        assert [c.core_id for c in capture.cores] == [0, 1]
        for core_id in (0, 1):
            core = capture.core(core_id)
            assert core is not None
            assert (core.note.stream_end, core.note.end_state, core.note.end_error) == ("stop", "stopped", "none")
            assert core.note.capacity == 0
            assert list(core.events()) == []


@pytest.mark.parametrize("core", ["0", "1"])
def test_stream_decode_selects_a_core_without_trace_bytes(tmp_path: Path, core: str) -> None:
    p = run_main("decode", _decodable_stream(tmp_path, *_IDLE_CORES), "--core", core, "--debug", expect=cli.EXIT_OK)
    lines = p.stdout.splitlines()
    assert f"# core              {core}  owner=fw" in lines
    assert "# stream            end=stop  state=stopped  error=none" in lines
    assert f"# raw_buffer       core={core}  bytes=0" in lines
    assert "# summary           instructions=0  syncs=0  traps=0  gaps=0" in lines


def test_stream_decode_names_present_cores(tmp_path: Path) -> None:
    path = _decodable_stream(tmp_path, _stream_core(1), _epoch(1, 1, _bank(BASE)))
    p = run_main("decode", path, "--core", "0", expect=cli.EXIT_CORE_NOT_FOUND)
    assert "Present cores 1." in p.stderr


def test_coredump_real_capture() -> None:
    capture = coredump.load(C5_COREDUMP)
    assert capture.source == "coredump"
    assert capture.fifo_emptied is None
    (buf,) = capture.cores
    assert buf.segment_index == 9
    assert buf.capacity == 4096
    assert buf.memory_mode == abi.MemoryMode.LOOP
    assert buf.encoder_params is not None


def test_coredump_rejects_non_elf(tmp_path: Path) -> None:
    path = _write(tmp_path, b"\x7fELF" + bytes(60), "bad.elf")
    with pytest.raises(ContainerError, match="is not a valid ELF file"):
        coredump.load(path)


def test_coredump_rejects_executable() -> None:
    with pytest.raises(ContainerError, match="is not a core file"):
        coredump.load(C5_ELF)


_NOTE_NAME = abi.NOTE_NAME.encode() + b"\x00"


def _patched_coredump(tmp_path: Path, offset_from_desc: int, value: bytes) -> Path:
    data = bytearray(C5_COREDUMP.read_bytes())
    desc = data.index(_NOTE_NAME) + len(_NOTE_NAME)
    data[desc + offset_from_desc : desc + offset_from_desc + len(value)] = value
    return _write(tmp_path, bytes(data), "coredump.elf")


@pytest.mark.parametrize(
    ("offset", "value", "fragment"),
    [
        # n_type sits 4 bytes before the name
        (-len(_NOTE_NAME) - 4, struct.pack("<I", abi.NOTE_TYPE + 1), "has no ESP_RISCV_TRACE note"),
        (0, struct.pack("<I", 0), "has a malformed ESP_RISCV_TRACE note. bad magic"),
        # segment_vaddr of the first record
        (abi.NOTE_HEADER_SIZE + 16, struct.pack("<I", 0x4FF00000), "but no PT_LOAD matches"),
    ],
    ids=["no_note", "bad_note", "no_segment"],
)
def test_coredump_rejects_patched(tmp_path: Path, offset: int, value: bytes, fragment: str) -> None:
    with pytest.raises(ContainerError, match=fragment):
        coredump.load(_patched_coredump(tmp_path, offset, value))


@pytest.mark.parametrize(("path", "source"), [(C5_STOP, "espt"), (C5_COREDUMP, "coredump")])
def test_load_detects_format(path: Path, source: str) -> None:
    assert containers.load(path).source == source


def test_load_rejects_unknown_format(tmp_path: Path) -> None:
    with pytest.raises(ContainerError, match="is neither an ESPT trace file nor a coredump ELF"):
        containers.load(_write(tmp_path, b"not a trace file", "unknown.bin"))
