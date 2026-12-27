//! CTC and hybrid decode for Comilla, over ONNX Runtime logits.
//!
//! [`ctc`] ports `Engine/Beam.h` and the CTC-only beam. [`hybrid`] ports the
//! `Engine/main.cpp` loop that scores `0.9 · decoder_step + 0.1 · CTC prefix`.
//! [`session`] wraps the encoder+CTC graph and, optionally, `decoder_step.onnx`.
//!
//! See README.md for the I/O contract.

pub mod ctc;
pub mod hybrid;
pub mod session;
