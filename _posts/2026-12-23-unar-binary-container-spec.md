---
layout: post
title: "UNAR: Devlog & Specification for a 16-Byte Aligned Audio ML Container"
date: 2026-12-23 21:30:00+0400
last_updated: 2026-12-23
inline: false
related_posts: true
tags: audio-ml dsp systems binary-format neural-audio
categories: systems
---

> **Living Devlog:** This post is the canonical thread tracking **UNAR (Unified Neural Audio Representation)**—from the v0.1 binary spec through CLI tooling, `mmap` streaming, and neural latent benchmarks. New milestones are appended under [Devlog Updates](#devlog-updates) as they ship.

---

### Jump to Entry

* [2026-12-23 — Entry 01: v0.1 Binary Spec & Bit-Exact Verification](#2026-12-23--entry-01-v01-binary-spec--bit-exact-verification)
* [Roadmap](#roadmap)

---

### Why UNAR?

When you train audio models or serialize DSP pipelines today, your project ends up fragmented across half a dozen disconnected files: raw `.wav` waveforms for ground truth, cached `.npy`/`.pt` tensors for spectrograms, sidecar JSONs for metadata or effect parameters, and separate binary blobs for neural codec tokens or latent embeddings.

Every time you load a batch or reconstruct a session, you burn CPU cycles parsing text headers, reallocating heap buffers, and handling unaligned memory accesses.

**UNAR** solves this with a deterministic, 16-byte aligned, `mmap`-ready binary container format that keeps raw lossless audio, spectral features, DSP parameter graphs, and neural latents in a single self-describing file.

---

## Devlog Updates

### 2026-12-23 — Entry 01: v0.1 Binary Spec & Bit-Exact Verification

The v0.1 specification is finalized. Here is the architecture and initial verification breakdown.

#### 1. Design Principles: Zero-Copy & Forward Compatibility

* **Little-Endian Everywhere:** All multi-byte fields use explicit little-endian byte order.
* **Strict 16-Byte Alignment:** Every chunk header and payload begins on a 16-byte boundary (`offset % 16 == 0`), with unused trailing bytes zero-padded (`0x00`). This allows direct `mmap()` pointer casting straight into SIMD (SSE/AVX/NEON) and GPU buffers without unaligned loads or heap copies.
* **Skip-Safe Forward Compatibility:** Every chunk starts with a fixed 16-byte header containing its exact `payload_size`. Older parsers encountering an unknown FourCC tag simply advance by `align_up(16 + payload_size, 16)` without failing.
* **64-Bit Sizes & Offsets:** All chunk sizes and offsets use `uint64_t`, eliminating the classic 4 GB RIFF/WAVE ceiling.

#### 2. Binary Layout Overview

A `.unar` file opens with a fixed 32-byte global header (`"UNAR"` magic, version, flags, chunk count, total file size, and optional index offset), followed by 16-byte aligned FourCC chunks:

```text
+-------------------------------------------------------+
|  GLOBAL HEADER  (32 bytes, offset 0x00)               |
+-------------------------------------------------------+
|  CHUNK 0  [ChunkHeader (16 B) + Payload + 0-Pad]      |  <- 16-byte aligned
+-------------------------------------------------------+
|  CHUNK 1  [ChunkHeader (16 B) + Payload + 0-Pad]      |  <- 16-byte aligned
+-------------------------------------------------------+
|  ...                                                  |
+-------------------------------------------------------+
|  INDEX CHUNK  (`INDX`)  (optional, at EOF)            |  <- O(1) chunk lookup
+-------------------------------------------------------+

```

The universal 16-byte chunk header keeps traversal trivial:

```c
next_offset = current_offset + align_up(16 + payload_size, 16);

```

#### 3. The FourCC Chunk Registry

Rather than forcing every workflow into one rigid schema, UNAR uses composable FourCC chunks:

| Chunk ID | Purpose | Key Details |
| --- | --- | --- |
| **`META`** | Core Audio Metadata (Required) | Sample rate, channels, bit depth, total frames, BPM, key signature, plus optional UTF-8 `key=value\0` tail. |
| **`PCMA`** | Raw Audio Waveform | Lossless interleaved or planar PCM (`int16`, `int24`, `float32`, `float64`). |
| **`SPEC`** | Precomputed Spectrograms | Caches Complex STFT, Magnitude, or Log-Mel tensors (`fft_size`, `hop_size`, window type, float data) to skip recomputation during training. |
| **`FXCH`** | DSP / Effect Chain | Ordered graph of DSP nodes (`effect_id`, `enabled`, `wet_dry_mix`, and `(param_id, float value)` pairs). |
| **`NLAT`** | Neural Latent Representation | Stores RVQ codec tokens, autoencoder latents, or conditioning embeddings (`float32`/`float16`/`bfloat16`/`int32`, shape array, raw tensor bytes). |
| **`INDX`** | Footer Index Table | Fixed 16-byte `(chunk_id, file_offset)` entries for $O(1)$ random access without linear scanning. |
| **`CSUM`** | Integrity Checksum | CRC32 or xxHash64 over preceding bytes to catch corrupted dataset shards before training starts. |

**Standardized DSP State (`FXCH`):** To make audio production and differentiable DSP datasets reproducible, `effect_table.md` defines a starter v0.1 registry of `effect_id` and `param_id` values—covering Gain/Trim (`0x0001`), Parametric EQ (`0x0002`), Compressor (`0x0003`), Saturation/Waveshaper (`0x0004`), Algorithmic Reverb (`0x0005`), Delay (`0x0006`), Stereo Width / M-S (`0x0007`), and Limiter (`0x0008`), with `0x0100+` reserved for custom and neural FX nodes.

#### 4. Bit-Exact Lossless WAV Round-Trip Verification

Because `PCMA` stores uncompressed samples verbatim, reconstructing a standard RIFF/WAVE file from `.unar` is bit-exact.

Verified against a reference stereo **24-bit / 44.1 kHz** stream (`5,395,359` frames):

* **Exact PCM Data Size:** `43,162,872` bytes (`5,395,359 × 2 ch × 4 bytes` in 32-bit slots)
* **Aligned `PCMA` Payload:** `43,162,880` bytes (padded +8 bytes to hit the 16-byte boundary)

Logical length calculations always rely on `META` (`total_frames`, `channels`) rather than the padded chunk size, so trailing alignment bytes never leak into reconstructed audio. Round-trip integrity is verified via identical MD5 hashes from `ffmpeg`:

```bash
ffmpeg -i original.wav -f hash -hash md5 -
ffmpeg -i rebuilt.wav  -f hash -hash md5 -

```

---

## Roadmap

* [x] Binary container specification with 16-byte aligned chunks (`META`, `PCMA`, `INDX`)
* [ ] Lossless `unar` ↔ `.wav` CLI extractor
* [ ] Streaming decoder & `mmap`-backed playback engine
* [ ] Neural representation / latent token chunk writers alongside `PCMA`
* [ ] Formal `CSUM` integrity validation

`#AudioML` `#DSP` `#SystemsProgramming` `#BinaryFormat` `#NeuralAudio`
