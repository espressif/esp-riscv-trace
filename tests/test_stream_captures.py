# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: Apache-2.0
"""Load and decode the real version 2 stream captures in tests/<target>/stream_*.esptrace."""

from __future__ import annotations

import functools
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import pytest
from helpers import APPS, IDF_ENV_VARS, TESTS

from esp_riscv_trace import ElfShaStatus, open_capture
from esp_riscv_trace.containers import espt
from esp_riscv_trace.decoder.reconstruct import GapReason
from esp_riscv_trace.ir.events import TraceGap, TraceInstruction, TraceTrap

STOPPED = espt.RvocState.STOPPED
NO_ERROR = espt.RvocError.NONE
UNKNOWN = 0xFF
ILLEGAL_INSTRUCTION = 2

EB = GapReason.EPOCH_BOUNDARY
TD = GapReason.TRACE_DISABLED
PF = GapReason.PARTIAL_FRAME
UT = GapReason.UNTRACED
OOI = GapReason.PC_OUT_OF_IMAGE

# Debug-mode pcs of the start halt that PT 1.0 traces into the first epoch
PT10_START_GAP_PCS = [0x20000838, 0x2000083C]
GAP_PC = re.compile(r"pc=(0x[0-9a-f]+)")


@dataclass(frozen=True)
class CoreExpect:
    """Expected numbers of one core of a stream capture."""

    epochs: int
    state: int
    error: int
    instructions: int
    gaps: dict[GapReason, int]


@dataclass(frozen=True)
class Fixture:
    """One stream capture, its app ELF and what it holds."""

    target: str
    name: str
    status: espt.TerminalStatus
    cores: dict[int, CoreExpect]
    # epc of the one exception trap of core 0, the abort inside panic_abort
    panic_epc: int | None = None

    @property
    def path(self) -> Path:
        return TESTS / self.target / f"stream_{self.name}.esptrace"

    @property
    def elf(self) -> Path:
        return APPS / f"{self.target}_stream.elf"


FIXTURES = [
    Fixture(
        "esp32c5",
        "stop",
        espt.TerminalStatus.STOP,
        {0: CoreExpect(29, STOPPED, NO_ERROR, 150_525, {EB: 28, TD: 29, PF: 26, UT: 582})},
    ),
    Fixture(
        "esp32c5",
        "panic",
        espt.TerminalStatus.PANIC,
        {0: CoreExpect(37, STOPPED, NO_ERROR, 195_414, {EB: 36, TD: 37, PF: 35, UT: 760})},
        panic_epc=0x4080709A,
    ),
    Fixture(
        "esp32c5",
        "reset",
        espt.TerminalStatus.RESET,
        {0: CoreExpect(28, UNKNOWN, UNKNOWN, 150_097, {EB: 27, TD: 28, PF: 26, UT: 582})},
    ),
    Fixture(
        "esp32c5",
        "tag_mismatch",
        espt.TerminalStatus.TAG_MISMATCH,
        {0: CoreExpect(29, UNKNOWN, UNKNOWN, 155_499, {EB: 28, TD: 29, PF: 29, UT: 602})},
    ),
    Fixture(
        "esp32c6",
        "stop",
        espt.TerminalStatus.STOP,
        {0: CoreExpect(24, STOPPED, NO_ERROR, 30_938, {EB: 23, PF: 19, OOI: 196})},
    ),
    Fixture(
        "esp32c6",
        "panic",
        espt.TerminalStatus.PANIC,
        {0: CoreExpect(38, STOPPED, NO_ERROR, 47_458, {EB: 37, PF: 23, OOI: 299, UT: 1})},
        panic_epc=0x40805890,
    ),
    Fixture(
        "esp32s31",
        "stop",
        espt.TerminalStatus.STOP,
        {
            0: CoreExpect(35, STOPPED, NO_ERROR, 194_721, {EB: 34, TD: 35, PF: 32, UT: 393}),
            1: CoreExpect(28, STOPPED, NO_ERROR, 174_208, {EB: 27, TD: 28, PF: 27, UT: 391}),
        },
    ),
    Fixture(
        "esp32s31",
        "panic",
        espt.TerminalStatus.PANIC,
        {
            0: CoreExpect(52, STOPPED, NO_ERROR, 286_148, {EB: 51, TD: 52, PF: 49, UT: 586}),
            1: CoreExpect(41, STOPPED, NO_ERROR, 255_694, {EB: 40, TD: 41, PF: 40, UT: 573}),
        },
        panic_epc=0x2F00794A,
    ),
]
IDS = [f"{f.target}-{f.name}" for f in FIXTURES]


@dataclass(frozen=True)
class CoreDecode:
    """Counts of one decoded core, its exception traps and the out-of-image gap pcs of its first epoch."""

    elf_sha_status: ElfShaStatus
    instructions: int
    gaps: Counter[str]
    # (cause, epc, function of epc) of every exception trap
    exceptions: list[tuple[int, int | None, str | None]]
    epoch1_out_of_image_pcs: list[int]


@functools.cache
def _decode(path: Path, elf: Path) -> dict[int, CoreDecode]:
    env = {k: v for k, v in os.environ.items() if k not in IDF_ENV_VARS}
    result: dict[int, CoreDecode] = {}
    with mock.patch.dict(os.environ, env, clear=True), open_capture(path, elf=elf) as capture:
        for core in capture.cores:
            instructions = 0
            gaps: Counter[str] = Counter()
            exceptions: list[tuple[int, int | None, str | None]] = []
            epoch1_pcs: list[int] = []
            for event in core.events():
                if isinstance(event, TraceInstruction):
                    instructions += 1
                elif isinstance(event, TraceGap):
                    gaps[event.reason] += 1
                    match = GAP_PC.search(event.detail)
                    if event.reason == OOI and not gaps[EB] and match:
                        epoch1_pcs.append(int(match.group(1), 16))
                elif isinstance(event, TraceTrap) and not event.interrupt:
                    function = capture.resolve(event.epc).function if event.epc is not None else None
                    exceptions.append((event.cause, event.epc, function))
            result[core.core_id] = CoreDecode(core.note.elf_sha_status, instructions, gaps, exceptions, epoch1_pcs)
    return result


def decode(fixture: Fixture) -> dict[int, CoreDecode]:
    """Decode every core once, without the ESP-IDF environment so no ROM ELF changes the counts."""
    return _decode(fixture.path, fixture.elf)


@pytest.mark.parametrize("fixture", FIXTURES, ids=IDS)
def test_stream_capture_records(fixture: Fixture) -> None:
    capture = espt.load(fixture.path)
    stream = capture.stream
    assert stream is not None
    assert stream.status == fixture.status
    assert stream.truncated_tail is None
    epochs = Counter(e.core_id for e in capture.epochs)
    assert dict(epochs) == {core: expect.epochs for core, expect in fixture.cores.items()}
    assert all(e.raw for e in capture.epochs)
    assert [(t.core_id, t.state, t.error, t.last_seq) for t in stream.terminal_cores] == [
        (core, expect.state, expect.error, expect.epochs) for core, expect in fixture.cores.items()
    ]


@pytest.mark.parametrize("fixture", FIXTURES, ids=IDS)
def test_stream_capture_decode(fixture: Fixture) -> None:
    decoded = decode(fixture)
    assert sorted(decoded) == sorted(fixture.cores)
    for core, expect in fixture.cores.items():
        got = decoded[core]
        assert got.elf_sha_status == ElfShaStatus.MATCH
        assert got.gaps[EB] == expect.epochs - 1
        assert (got.instructions, dict(got.gaps)) == (expect.instructions, expect.gaps)


@pytest.mark.parametrize("fixture", [f for f in FIXTURES if f.panic_epc is not None], ids=lambda f: f.target)
def test_stream_panic_holds_the_abort_trap(fixture: Fixture) -> None:
    # The trace goes on into the panic handler after the trap
    assert decode(fixture)[0].exceptions == [(ILLEGAL_INSTRUCTION, fixture.panic_epc, "panic_abort")]


@pytest.mark.parametrize("fixture", [f for f in FIXTURES if f.target == "esp32c6"], ids=lambda f: f.name)
def test_pt10_stream_reports_the_start_halt_as_gaps(fixture: Fixture) -> None:
    assert decode(fixture)[0].epoch1_out_of_image_pcs == PT10_START_GAP_PCS
