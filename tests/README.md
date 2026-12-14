# esp-riscv-trace Tests

The unit tests build their trace packets in Python. `test_captures.py` decodes real captures and compares the output
with the `expected_*` files. For `decode` only the header, marker and summary lines are compared, because the full
instruction listing is several MB per capture. A SHA-256 of the instruction lines pins them. `decode --last`,
`history`, `stats` and `profile` outputs are compared in full.

`test_instruction_objdump.py` compares both instruction decoders with `riscv32-esp-elf-objdump` over every app ELF:
the control-flow class, link and target of every instruction, and the register effects and text of each distinct
instruction word. It finds objdump on `PATH` or in the ESP-IDF tools directory and is skipped without it.
`test_semantics.py` covers what the ELFs lack, such as the ordering bits of the AMOs, and checks that the two decoders
agree on control flow for every compressed encoding.

## Test Data

Every target has the same captures, taken with the ESP-IDF OpenOCD trace test app
(`components/esp_riscv_trace/test_apps/openocd`) built from a clean ESP-IDF checkout of `c66245e0ae0`. One app build
per target serves all three captures:

| File | Capture |
| --- | --- |
| `<target>/stop.esptrace` | OpenOCD loop capture, stopped by `esp riscv_trace stop` |
| `<target>/panic_stop.esptrace` | OpenOCD loop capture, finalized by a panic |
| `<target>/coredump.elf` | core dump of a panic, saved as a core ELF |
| `built_apps/<target>.elf` | the app ELF of all three captures |

Every capture stores the SHA-256 of its app ELF. Replace the captures and the ELF together.

`built_apps/esp32p4.elf` is the same app built for ESP32-P4 and has no captures. It adds the instructions of another
trace-capable chip to the objdump comparison. Build it as below with `set-target esp32p4 build`, without `flash`. Its
SHA-256 starts with `d34c6aea`. If an app ELF is replaced, update `MIN_DISTINCT_WORDS` in
`test_instruction_objdump.py` from the counts its comment describes.

### Stream Captures

`test_stream_captures.py` loads and decodes version 2 stream captures, taken with the same app built from ESP-IDF
`19e73c1e465` (branch `riscv_trace_streaming`). Each target has its own app build for its stream captures:

| File | Capture |
| --- | --- |
| `<target>/stream_stop.esptrace` | stream capture, stopped by `esp riscv_trace stop` |
| `<target>/stream_panic.esptrace` | stream capture, ended by a panic |
| `esp32c5/stream_reset.esptrace` | stream capture, ended by `reset run` |
| `esp32c5/stream_tag_mismatch.esptrace` | stream capture, ended by a session tag the host did not write |
| `built_apps/<target>_stream.elf` | the app ELF of the stream captures of that target |

The targets are ESP32-C5, ESP32-C6 (PT 1.0) and ESP32-S31 (two cores). The SHA-256 of the stream ELFs starts with
`ec6bb271` (C5), `8f2117f5` (C6) and `1ef01d00` (S31). The test checks the numbers of each file. Replacing a capture
or its ELF needs new numbers in `FIXTURES`.

## Update the Captures

Build the app with OpenOCD trace control, core dump to UART and a reproducible build. The app uses a minimal build,
so `COMPONENTS` adds `espcoredump`. Autostart is off, because it would disable OpenOCD start and stop.

The build reproduces the committed ELF byte for byte when:

- ESP-IDF is a clean checkout of `c66245e0ae0` with its tags, so `IDF_VER` has no `-dirty` suffix, and its tools
  come from that checkout's `install.sh`.
- The ESP-IDF path contains no symlink. On macOS `/tmp` is a symlink, so do not build under it.
- The build directory is inside the app directory, as below.

```sh
cd $IDF_PATH/components/esp_riscv_trace/test_apps/openocd
cat > /tmp/sdkconfig.fixture <<'CFG'
# CONFIG_ESP_RISCV_TRACE_AUTOSTART is not set
CONFIG_ESP_RISCV_TRACE_OPENOCD=y
CONFIG_ESP_COREDUMP_ENABLE_TO_UART=y
CONFIG_ESP_COREDUMP_UART_DELAY=0
CONFIG_ESP_COREDUMP_DECODE_DISABLE=y
CONFIG_APP_REPRODUCIBLE_BUILD=y
CONFIG_APP_PROJECT_VER_FROM_CONFIG=y
CONFIG_APP_PROJECT_VER="1"
CFG
idf.py -B build_<target> -D SDKCONFIG=build_<target>/sdkconfig -D "COMPONENTS=main;espcoredump" \
    -D SDKCONFIG_DEFAULTS="sdkconfig.defaults;/tmp/sdkconfig.fixture" set-target <target> build flash
cp build_<target>/riscv_trace_openocd_test.elf <this repo>/tests/built_apps/<target>.elf
```

Run OpenOCD with the `esp riscv_trace` commands, for example `openocd -f board/<target>-builtin.cfg`, and use its
telnet console. The app console is on the external UART. On PT 1.0 targets (ESP32-C6) the OpenOCD build must stop the
encoder before the stop halt, otherwise `stop.esptrace` holds only Debug ROM code. openocd-esp32 MR 929 adds that stop.

1. `stop.esptrace`: `reset run`, wait for `riscv_trace_ocd: ready` on the console, then
   `esp riscv_trace start loop tests/<target>/stop.esptrace`, wait 1 s, `esp riscv_trace stop`.
2. `panic_stop.esptrace`: the same, but type `panic` on the console after 1 s, wait for the halt, then
   `esp riscv_trace stop`.
3. `coredump.elf`: `reset run`, wait for `riscv_trace_ocd: ready`, `esp riscv_trace start loop <any file>`, then
   `shutdown`. The encoder keeps running on every core. Type `panic` on the console, save the lines between
   `CORE DUMP START` and `CORE DUMP END` to `coredump.b64` and convert them to a core ELF:

   ```sh
   esp-coredump --chip <target> info_corefile -t b64 -c coredump.b64 -s tests/<target>/coredump.elf \
       tests/built_apps/<target>.elf
   ```

### Update the Stream Captures

Build the app as above from ESP-IDF `19e73c1e465`, with the same `sdkconfig.fixture`, in a build directory such as
`build_<target>_stream`, and copy the ELF to `tests/built_apps/<target>_stream.elf`. The OpenOCD build needs stream
support (openocd-esp32 branch `riscv_trace_streaming`). Each capture starts after `reset run` and
`riscv_trace_ocd: ready`, with `idle` typed on the console, then `esp riscv_trace start stream
tests/<target>/stream_<name>.esptrace`. After 2 s (3 s on ESP32-C5) end it with

- `stream_stop`, `esp riscv_trace stop`
- `stream_panic`, `panic` typed on the console
- `stream_reset`, `reset run`
- `stream_tag_mismatch`, `mwh <RVOC address + 6> 0x1234`, with the RVOC address from `esp riscv_trace info`

and wait for the `ended (` line in the OpenOCD log. Then update the numbers in `test_stream_captures.py` from the
decoded files.

## Update the Expected Output

```sh
python tests/test_captures.py --update
```

The script runs the CLI from the repository root, because the expected files hold the relative capture path in the
`# source` line. It runs it without `IDF_PATH` and `ESP_ROM_ELF_DIR`, so ROM ELF lookup never changes the output.
Review the diff of the `expected_*` files before committing them.

`test_cli.py` also checks content of `esp32c5/stop.esptrace`, for example `branchy_work()` as the top row of `stats`.
Replacing that capture can need updates there too.
