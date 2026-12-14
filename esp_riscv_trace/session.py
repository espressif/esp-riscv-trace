# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: Apache-2.0
"""Load a capture with its ELF files and prepare each core for decoding."""

from __future__ import annotations

import contextlib
import enum
import functools
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from esp_pylib.logger import log
from rich.markup import escape

from . import containers
from .containers import espt
from .containers.base import Capture, ContainerError, StreamCore, StreamStatus, TraceBuffer
from .decoder import ring
from .decoder.params import DecoderProfile, resolve_profile
from .decoder.pipeline import decode_epochs, decode_events
from .elf import CodeImage, SourceResolver
from .elf.dwarf import DwarfResolver
from .elf.image import ElfImage, ElfImageError
from .elf.layered import LayeredImage, LayeredResolver
from .elf.rom import (
    RomStatus,
    resolve_rom_elf,
)
from .errors import EspRiscvTraceError
from .exporters._format import short_sha
from .ir import (
    TraceCaptureNote,
    TraceEvent,
)
from .ir.capture_note import ElfShaStatus, InferredWrapState, compare_elf_sha
from .snapshot import abi
from .snapshot.chip import chip_name_from_id, is_riscv_trace_chip

# Receives each warning as plain text
WarnSink = Callable[[str], None]


def _log_warning(message: str) -> None:
    log.warn(escape(message))


class UsageError(EspRiscvTraceError):
    """A missing or contradicting option, reported as a usage problem."""


class ShaMismatch(EspRiscvTraceError):
    """The ELF SHA-256 differs from the one the capture recorded for a core."""

    def __init__(
        self, core_id: int, snapshot_sha: bytes | None, elf_sha: bytes | None, source: Path | None = None
    ) -> None:
        self.core_id = core_id
        self.snapshot_sha = snapshot_sha
        self.elf_sha = elf_sha
        where = f" of {source}" if source is not None else ""
        super().__init__(
            f"ELF SHA-256 mismatch for core {core_id}{where}. "
            f"snapshot={short_sha(snapshot_sha)} elf={short_sha(elf_sha)}"
        )


class _StallImage:
    """Code image used without ``--elf``.

    Every read returns ``C.JR ra``, an uninferable instruction, so the walker only advances on packet addresses.
    """

    _INSN = bytes([0x82, 0x80])

    def read(self, vaddr: int, size: int) -> bytes:
        return (self._INSN * ((size + 1) // 2))[:size]

    def symbol_at(self, vaddr: int) -> str | None:
        return None


@dataclass
class Session:
    """A loaded capture with its code image and source resolver."""

    cap: Capture
    chip: str
    elf: ElfImage | None
    image: CodeImage
    resolver: SourceResolver | None
    force_elf: bool
    rom_elf_path: str | None = None
    rom_elf_status: str | None = None


@dataclass
class CoreView:
    """One core of a session, prepared for decoding."""

    session: Session
    core_id: int
    address_mode: abi.AddressMode
    profile: DecoderProfile
    note: TraceCaptureNote
    # Buffer of a snapshot core and its chronological bytes, None for a stream core
    core: TraceBuffer | None = None
    linear: ring.LinearizedBuffer | None = None
    # Every epoch of a stream core in sequence order, None for one without bytes
    epochs: tuple[tuple[int, ring.LinearizedBuffer | None], ...] = ()

    def events(self) -> Iterator[TraceEvent]:
        """Yield the reconstructed events of this core."""
        if self.linear is not None:
            return decode_events(self.linear, self.profile, self.session.image, self.address_mode)
        return decode_epochs(self.epochs, self.profile, self.session.image, self.address_mode)


@contextlib.contextmanager
def open_session(
    capture: Path,
    *,
    elf: Path | None = None,
    rom_elf: Path | None = None,
    chip: str | None = None,
    force_elf: bool = False,
    require_elf: bool = False,
    warn: WarnSink = _log_warning,
) -> Iterator[Session]:
    """Check the options, load ``capture`` and its ELF files, and yield the session.

    Problems that do not stop decoding go to ``warn``, which logs them by default.
    """
    with open_sessions(
        [capture], elf=elf, rom_elf=rom_elf, chip=chip, force_elf=force_elf, require_elf=require_elf, warn=warn
    ) as sessions:
        yield sessions[0]


@contextlib.contextmanager
def open_sessions(
    captures: Sequence[Path],
    *,
    elf: Path | None = None,
    rom_elf: Path | None = None,
    chip: str | None = None,
    force_elf: bool = False,
    require_elf: bool = False,
    warn: WarnSink = _log_warning,
) -> Iterator[list[Session]]:
    """Like ``open_session`` for captures of one chip, which share the ELF files opened once.

    With more than one capture, each warning about a capture ends with its path.
    """
    if not captures:
        raise UsageError("no capture given")
    for capture in captures:
        if not capture.exists():
            raise FileNotFoundError(f"capture not found: {capture}")
    if require_elf and elf is None:
        raise UsageError("--elf is required for this command")
    if elf is not None and not elf.exists():
        raise FileNotFoundError(f"ELF not found: {elf}")
    if rom_elf is not None and elf is None:
        raise UsageError("--rom-elf requires --elf")

    caps: list[Capture] = []
    chip_name: str | None = None
    for capture in captures:
        cap_warn = warn if len(captures) == 1 else functools.partial(_warn_about, warn, capture)
        cap = _load_capture(capture, cap_warn)
        name = _resolve_chip(chip, cap, cap_warn)
        if name is None:
            raise UsageError("chip is not known. Pass --chip <name> or use a container that records target_id.")
        if chip_name is not None and name != chip_name:
            raise UsageError(f"{capture} is from {name}, the other captures are from {chip_name}")
        chip_name = name
        caps.append(cap)
    assert chip_name is not None

    with contextlib.ExitStack() as stack:
        app: ElfImage | None = None
        images: _CodeImages | None = None
        if elf is not None:
            app = stack.enter_context(ElfImage(elf))
            images = _CodeImages(stack, app, rom_elf, chip_name, warn)
        stall = _StallImage()
        sessions = []
        for cap in caps:
            image: CodeImage = stall
            resolver: SourceResolver | None = None
            rom_path: str | None = None
            rom_status: str | None = None
            if images is not None:
                image, resolver, rom_path, rom_status = images.for_revision(cap.chip_revision or 0)
            sessions.append(
                Session(
                    cap=cap,
                    chip=chip_name,
                    elf=app,
                    image=image,
                    resolver=resolver,
                    force_elf=force_elf,
                    rom_elf_path=rom_path,
                    rom_elf_status=rom_status,
                )
            )
        yield sessions


def _warn_about(warn: WarnSink, capture: Path, message: str) -> None:
    warn(f"{message} ({capture})")


def _load_capture(capture: Path, warn: WarnSink) -> Capture:
    cap = containers.load(capture)
    if cap.fifo_emptied is False:
        warn("the encoder FIFO did not empty at stop, the end of the trace may be missing")
    if cap.stream is not None:
        _warn_stream(cap.stream, warn)
    if cap.abi_minor > abi.ABI_MINOR:
        warn(
            f"capture uses snapshot ABI {cap.abi_major}.{cap.abi_minor}, this decoder supports "
            f"{abi.ABI_MAJOR}.{abi.ABI_MINOR}. Newer fields are ignored, update esp-riscv-trace"
        )
    return cap


def _warn_stream(stream: StreamStatus, warn: WarnSink) -> None:
    if stream.truncated_tail is not None:
        off, size = stream.truncated_tail
        warn(f"dropped a truncated record of {size} bytes at offset {off}")
    if stream.status is None:
        warn("the stream has no TERMINAL record, the capture did not end cleanly")
    elif stream.status != espt.TerminalStatus.STOP:
        warn(f"the capture ended with {abi.enum_name(espt.TerminalStatus, stream.status)}")
    for entry in stream.terminal_cores:
        if espt.TERMINAL_UNKNOWN in (entry.state, entry.error):
            warn(f"OpenOCD did not read the final state of core {entry.core_id}, the end of its trace may be missing")
        elif entry.state != espt.RvocState.STOPPED or entry.error != espt.RvocError.NONE:
            state = abi.enum_name(espt.RvocState, entry.state)
            error = abi.enum_name(espt.RvocError, entry.error)
            warn(f"core {entry.core_id} ended in state {state} with error {error}, part of its trace may be missing")


def iter_cores(session: Session, core_filter: int | None) -> Iterator[CoreView]:
    """Yield one view per selected core in container order, raising ``ShaMismatch`` unless forced."""
    for core in session.cap.cores:
        if core_filter is None or core.core_id == core_filter:
            yield _snapshot_view(session, core)
    for stream_core in session.cap.stream_cores:
        if core_filter is None or stream_core.core_id == core_filter:
            yield _stream_view(session, stream_core)


def _snapshot_view(session: Session, core: TraceBuffer) -> CoreView:
    profile = resolve_profile(session.chip, core.encoder_params)
    linear = ring.linearize(core)
    note = build_capture_note(session, core, profile, linear)
    _check_sha(session, note)
    address_mode = _address_mode(core.core_id, core.address_mode)
    return CoreView(session, core.core_id, address_mode, profile, note, core=core, linear=linear)


def _stream_view(session: Session, core: StreamCore) -> CoreView:
    """Prepare a stream core, with no epochs when it wrote none."""
    epochs = [e for e in session.cap.epochs if e.core_id == core.core_id]
    profile = resolve_profile(session.chip, core.encoder_params)
    note = _stream_note(session, core.desc, profile, sum(len(e.raw) for e in epochs))
    _check_sha(session, note)
    address_mode = _address_mode(core.core_id, core.desc.address_mode)
    buffers = [(e.seq, e.buffer()) for e in epochs]
    linears = tuple((seq, None if buf is None else ring.linearize(buf)) for seq, buf in buffers)
    return CoreView(session, core.core_id, address_mode, profile, note, epochs=linears)


def _address_mode(core_id: int, value: int) -> abi.AddressMode:
    try:
        return abi.AddressMode(value)
    except ValueError:
        raise ContainerError(f"core {core_id} has unsupported address_mode {value}") from None


def _check_sha(session: Session, note: TraceCaptureNote) -> None:
    if not session.force_elf and note.elf_sha_status == ElfShaStatus.MISMATCH:
        raise ShaMismatch(note.core_id, note.snapshot_app_elf_sha256, note.elf_sha256, source=session.cap.source_path)


def build_capture_note(
    session: Session,
    core: TraceBuffer,
    profile: DecoderProfile,
    linear: ring.LinearizedBuffer | None = None,
) -> TraceCaptureNote:
    """Describe the capture, the core and the ELF check for the output header."""
    wrap_state, wrap_reason = _wrap_state_view(core.wrap_state, linear)
    return _capture_note(
        session,
        core,
        profile,
        memory_mode=core.memory_mode,
        wrap_state=wrap_state,
        wrap_reason=wrap_reason,
        size=core.capacity,
        head_offset=core.head_offset,
    )


def _stream_note(session: Session, desc: abi.CoreDesc, profile: DecoderProfile, size: int) -> TraceCaptureNote:
    """Describe a stream core as one linear buffer of the ``size`` bytes of its epochs."""
    return _capture_note(
        session,
        desc,
        profile,
        memory_mode=int(abi.MemoryMode.LINEAR),
        wrap_state=abi.enum_name(abi.WrapState, int(abi.WrapState.NOT_WRAPPED)),
        wrap_reason=None,
        size=size,
        head_offset=size,
    )


def _capture_note(
    session: Session,
    core: TraceBuffer | abi.CoreDesc,
    profile: DecoderProfile,
    *,
    memory_mode: int,
    wrap_state: str,
    wrap_reason: str | None,
    size: int,
    head_offset: int,
) -> TraceCaptureNote:
    """Describe the capture and the ELF check with the descriptor fields of ``core`` and the given buffer layout."""
    capture = session.cap
    snapshot_sha = capture.app_elf_sha256
    elf_sha: bytes | None = None
    elf_path: str | None = None
    if session.elf is not None:
        elf_sha = session.elf.sha256()
        elf_path = str(session.elf.path)
    # The containers keep only a full digest, so this compares all of it
    recorded = snapshot_sha or b""
    status = compare_elf_sha(recorded, len(recorded), elf_sha)
    stream_end, end_state, end_error = _stream_end(capture.stream, core.core_id)
    return TraceCaptureNote(
        source=str(capture.source_path),
        chip=session.chip,
        core_id=core.core_id,
        packet_format=abi.enum_name(abi.PacketFormat, profile.packet_format),
        address_mode=abi.enum_name(abi.AddressMode, core.address_mode),
        memory_mode=abi.enum_name(abi.MemoryMode, memory_mode),
        resync_mode=abi.enum_name(abi.ResyncMode, core.resync_mode),
        resync_threshold=core.resync_threshold,
        wrap_state=wrap_state,
        capacity=size,
        head_offset=head_offset,
        fifo_status_raw=core.fifo_status_raw,
        intr_status_raw=core.intr_status_raw,
        fifo_empty=bool(core.fifo_empty),
        memory_full=bool(core.memory_full),
        fifo_overflow=bool(core.fifo_overflow),
        capture_reason=abi.enum_name(abi.CaptureReason, capture.capture_reason),
        owner=abi.enum_name(abi.Owner, core.owner),
        target_id=capture.target_id,
        chip_revision=capture.chip_revision,
        snapshot_app_elf_sha256=snapshot_sha,
        elf_path=elf_path,
        elf_sha256=elf_sha,
        elf_sha_status=status,
        wrap_reason=wrap_reason,
        rom_elf_path=session.rom_elf_path,
        rom_elf_status=session.rom_elf_status,
        fifo_emptied=capture.fifo_emptied,
        abi_major=capture.abi_major,
        abi_minor=capture.abi_minor,
        stream_end=stream_end,
        end_state=end_state,
        end_error=end_error,
    )


def _stream_end(stream: StreamStatus | None, core_id: int) -> tuple[str | None, str | None, str | None]:
    """Return the stream status and the core's final RVOC state and error."""
    if stream is None:
        return None, None, None
    if stream.status is None:
        return "unterminated", None, None
    end = abi.enum_name(espt.TerminalStatus, stream.status)
    entry = next((c for c in stream.terminal_cores if c.core_id == core_id), None)
    if entry is None:
        return end, None, None
    return end, _terminal_name(espt.RvocState, entry.state), _terminal_name(espt.RvocError, entry.error)


def _terminal_name(cls: type[enum.IntEnum], value: int) -> str:
    """Return the name of a TERMINAL state or error, ``unknown`` when OpenOCD did not read it."""
    return "unknown" if value == espt.TERMINAL_UNKNOWN else abi.enum_name(cls, value)


def _resolve_chip(chip: str | None, cap: Capture, warn: WarnSink) -> str | None:
    recorded = chip_name_from_id(cap.target_id) if cap.target_id is not None else None
    if chip is None:
        return recorded
    name = chip.strip().lower()
    if not is_riscv_trace_chip(name):
        raise UsageError(f"chip {chip!r} has no supported trace encoder")
    if recorded is not None and name != recorded:
        warn(f"--chip {name} overrides the chip recorded in the capture ({recorded})")
    return name


class _CodeImages:
    """The app ELF over the ROM ELF of each chip revision, with each ROM ELF opened once."""

    def __init__(
        self, stack: contextlib.ExitStack, app: ElfImage, rom_elf: Path | None, chip: str, warn: WarnSink
    ) -> None:
        self._stack = stack
        self._app = app
        self._app_resolver = _open_dwarf(app)
        self._rom_elf = rom_elf
        self._chip = chip
        self._warn = warn
        self._warned: set[str] = set()
        # ROM ELF and its resolver by path, None when it did not open
        self._roms: dict[Path, tuple[ElfImage, DwarfResolver] | None] = {}
        self._by_revision: dict[int, tuple[CodeImage, SourceResolver, str | None, RomStatus]] = {}

    def for_revision(self, revision: int) -> tuple[CodeImage, SourceResolver, str | None, RomStatus]:
        """Return the code image and source resolver of a capture of ``revision``, with the ROM ELF path and status."""
        if revision not in self._by_revision:
            rom, path, status = self._open_rom_elf(revision)
            if rom is None:
                self._by_revision[revision] = (self._app, self._app_resolver, path, status)
            else:
                image, resolver = LayeredImage(self._app, rom[0]), LayeredResolver(self._app_resolver, rom[1])
                self._by_revision[revision] = (image, resolver, path, status)
        return self._by_revision[revision]

    def _open_rom_elf(self, revision: int) -> tuple[tuple[ElfImage, DwarfResolver] | None, str | None, RomStatus]:
        """Open the ROM ELF from ``--rom-elf`` or the ESP-IDF environment, warn when it is unavailable."""
        path: Path | None
        if self._rom_elf is not None:
            path = self._rom_elf
            status = RomStatus.PROVIDED if path.is_file() else RomStatus.NOT_FOUND
        else:
            path, status = resolve_rom_elf(self._chip, revision)
        path_str = str(path) if path is not None else None
        if status == RomStatus.MISSING_ENV:
            self._warn_once("ROM ELF not searched, IDF_PATH or ESP_ROM_ELF_DIR is not set. Pass --rom-elf to use one")
            return None, None, status
        if status == RomStatus.NOT_FOUND or path is None:
            where = path_str if path_str is not None else f"{self._chip} revision {revision}"
            self._warn_once(f"ROM ELF not found for {where}, continuing without it")
            return None, path_str, status
        if path not in self._roms:
            try:
                rom = self._stack.enter_context(ElfImage(path))
                self._roms[path] = (rom, _open_dwarf(rom))
            except ElfImageError as exc:
                self._warn(f"{exc}, continuing without ROM ELF")
                self._roms[path] = None
        opened = self._roms[path]
        return opened, path_str, status if opened is not None else RomStatus.INVALID

    def _warn_once(self, message: str) -> None:
        if message not in self._warned:
            self._warned.add(message)
            self._warn(message)


def _open_dwarf(image: ElfImage) -> DwarfResolver:
    try:
        return DwarfResolver(image)
    except Exception as exc:
        raise ElfImageError(f"cannot parse DWARF from {image.path}") from exc


def _wrap_state_view(raw_wrap_state: int, linear: ring.LinearizedBuffer | None) -> tuple[str, str | None]:
    """Return the wrap state shown in the header and the reason when it was inferred."""
    raw_name = abi.enum_name(abi.WrapState, raw_wrap_state)
    if raw_wrap_state != int(abi.WrapState.UNKNOWN) or linear is None:
        return raw_name, None
    if not linear.wrap_state_inferred:
        return abi.enum_name(abi.WrapState, linear.wrap_state), None
    if linear.wrap_state == int(abi.WrapState.WRAPPED):
        return InferredWrapState.INFERRED_WRAPPED, linear.inference_reason
    if linear.wrap_state == int(abi.WrapState.NOT_WRAPPED):
        return InferredWrapState.INFERRED_NOT_WRAPPED, linear.inference_reason
    return raw_name, None


__all__ = [
    "CoreView",
    "Session",
    "ShaMismatch",
    "UsageError",
    "WarnSink",
    "build_capture_note",
    "iter_cores",
    "open_session",
    "open_sessions",
]
