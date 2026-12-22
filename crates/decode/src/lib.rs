//! CTC decode for Comilla: greedy and beam search over ONNX Runtime logits.
//!
//! [`ctc`] is the decoder core: a line-for-line port of `Engine/Beam.h` plus
//! the frame-paced beam driver that replaces the autoregressive loop in
//! `Engine/main.cpp` (the attention decoder is not part of the ONNX export).
//! [`session`] wraps the encoder+CTC ONNX graph from `ops/onnx/`.
//!
//! See README.md for the I/O contract.

pub mod ctc;
pub mod session;
