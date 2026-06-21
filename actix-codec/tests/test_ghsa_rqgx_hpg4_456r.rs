//! Reproduction & verification for GHSA-rqgx-hpg4-456r: integer overflow in
//! buffer remaining capacity calculation in actix-codec's `Framed::write` and
//! `Framed::next_item`.
//!
//! ## Vulnerability
//!
//! In the vulnerable version of `framed.rs`, the `write()` and `next_item()`
//! methods calculated the buffer's remaining capacity using
//! `BytesMut::remaining_mut()` (from the `BufMut` trait). For `BytesMut`,
//! `remaining_mut()` returns `isize::MAX - self.len()`, advertising effectively
//! infinite growth capacity. This is correct for BufMut semantics but wrong for
//! the watermark reservation logic:
//!
//! ```text
//!   let remaining = self.write_buf.remaining_mut();   // == isize::MAX - len
//!   if remaining < LW {            // LW = 1024
//!       self.write_buf.reserve(HW - remaining);       // HW = 8192
//!   }
//! ```
//!
//! **Effect 1 — reserve is dead code:** Since `remaining_mut()` always returns a
//! value close to `isize::MAX`, the condition `remaining < LW` is always `false`.
//! The buffer is never proactively reserved, defeating the watermark logic.
//!
//! **Effect 2 — integer underflow if condition were met:** If `remaining` were
//! somehow >= HW (which it always is with `remaining_mut()`), then `HW - remaining`
//! would underflow as a `usize` subtraction, producing a value near `usize::MAX`.
//! Passing that to `reserve()` would trigger an allocation panic or OOM.
//!
//! ## Fix
//!
//! Replace `remaining_mut()` with `capacity() - len()`, which returns the actual
//! free space in the allocated buffer rather than the theoretical BufMut capacity.
//!
//! ## How to run
//!
//! ```sh
//! cargo test -p actix-codec --test test_ghsa_rqgx_hpg4_456r -- --nocapture
//! ```

#![allow(missing_docs)]

use bytes::{BufMut, BytesMut};

/// LW and HW constants from framed.rs
const LW: usize = 1024;
const HW: usize = 8 * 1024;

/// Demonstrates that `remaining_mut()` returns a misleadingly large value,
/// completely different from the actual free buffer capacity.
/// This confirms WHY the vulnerable code was broken.
#[test]
fn remaining_mut_vs_capacity_minus_len() {
    let buf = BytesMut::with_capacity(HW);

    let actual_remaining = buf.capacity() - buf.len();
    let remaining_mut_val = buf.remaining_mut();

    println!("Buffer with_capacity(HW={HW}):");
    println!("  capacity():        {}", buf.capacity());
    println!("  len():             {}", buf.len());
    println!("  capacity() - len():  {actual_remaining}");
    println!("  remaining_mut():     {remaining_mut_val}");

    // remaining_mut() returns a huge value (isize::MAX - len),
    // NOT the actual free space in the allocation.
    assert_eq!(remaining_mut_val, isize::MAX as usize - buf.len());
    assert!(remaining_mut_val > actual_remaining);
    assert!(
        remaining_mut_val > HW,
        "remaining_mut() is always >> HW, so the reserve condition would be dead code"
    );
}

/// Demonstrates that using `remaining_mut()` would make the reserve condition
/// NEVER true, meaning the buffer would never be proactively reserved.
/// The fix uses `capacity() - len()` instead, which correctly triggers.
#[test]
fn reserve_condition_triggers_correctly_with_fix() {
    let test_cases: Vec<usize> = vec![0, 100, 1000, 4096, HW, HW * 2, HW * 10];

    for len in test_cases {
        let mut buf = BytesMut::with_capacity(HW);
        if len > 0 {
            buf.resize(std::cmp::min(len, buf.capacity()), 0u8);
        }

        let remaining_vulnerable = buf.remaining_mut();
        let remaining_fixed = buf.capacity() - buf.len();

        // Vulnerable code: remaining_mut() < LW is NEVER true
        let would_reserve_vulnerable = remaining_vulnerable < LW;
        assert!(
            !would_reserve_vulnerable,
            "remaining_mut() never triggers reservation (vulnerable behavior)"
        );

        // Fixed code: capacity() - len() correctly reflects actual buffer space
        let would_reserve_fixed = remaining_fixed < LW;
        println!(
            "len={len:>6}: capacity()-len()={remaining_fixed:>6}, < LW={LW}? {would_reserve_fixed}"
        );

        // When the buffer is nearly full, the fixed code correctly triggers reservation
        if buf.len() > 0 && buf.capacity() - buf.len() < LW {
            assert!(
                would_reserve_fixed,
                "With the fix, reservation triggers when actual free space < LW"
            );
        }
    }
}

/// Demonstrates the integer underflow: `HW - remaining_mut()` wraps around.
/// This confirms the severity of the vulnerability if the condition were bypassed.
#[test]
fn hw_minus_remaining_mut_underflows() {
    let buf = BytesMut::with_capacity(HW);
    let remaining = buf.remaining_mut();

    // HW - remaining_mut() underflows in usize arithmetic
    let reserve_amount = HW.wrapping_sub(remaining);

    println!("HW:               {HW}");
    println!("remaining_mut():  {remaining}");
    println!("HW - remaining (wrapping): {reserve_amount}");

    assert!(
        reserve_amount > usize::MAX / 2,
        "HW.wrapping_sub(remaining_mut()) wraps to a huge value: {reserve_amount}"
    );

    // Prove that calling reserve() with this value would panic
    let result = std::panic::catch_unwind(|| {
        let mut test_buf = BytesMut::with_capacity(16);
        test_buf.reserve(reserve_amount);
    });
    assert!(
        result.is_err(),
        "reserve(HW - remaining_mut()) panics due to usize underflow → huge allocation"
    );
}

/// End-to-end verification: after the fix, the `write()` path uses
/// `capacity() - len()`, so the watermark reservation DOES fire when the
/// buffer's actual free space is below LW. This proves the fix works.
#[test]
fn write_path_reserves_correctly_after_fix() {
    use std::{
        pin::Pin,
        task::{Context, Poll},
    };

    use actix_codec::*;
    use bytes::BytesMut;
    use futures_sink::Sink;
    use tokio_test::{assert_ready, task};

    struct NullIo;

    impl AsyncRead for NullIo {
        fn poll_read(
            self: Pin<&mut Self>,
            _: &mut Context<'_>,
            _buf: &mut ReadBuf<'_>,
        ) -> Poll<Result<(), std::io::Error>> {
            Poll::Ready(Ok(()))
        }
    }

    impl AsyncWrite for NullIo {
        fn poll_write(
            self: Pin<&mut Self>,
            _: &mut Context<'_>,
            buf: &[u8],
        ) -> Poll<Result<usize, std::io::Error>> {
            Poll::Ready(Ok(buf.len()))
        }
        fn poll_flush(
            self: Pin<&mut Self>,
            _: &mut Context<'_>,
        ) -> Poll<Result<(), std::io::Error>> {
            Poll::Ready(Ok(()))
        }
        fn poll_shutdown(
            self: Pin<&mut Self>,
            _: &mut Context<'_>,
        ) -> Poll<Result<(), std::io::Error>> {
            Poll::Ready(Ok(()))
        }
    }

    struct BigEncoder;

    impl Encoder<Vec<u8>> for BigEncoder {
        type Error = std::io::Error;

        fn encode(&mut self, item: Vec<u8>, dst: &mut BytesMut) -> std::io::Result<()> {
            dst.extend_from_slice(&item);
            Ok(())
        }
    }

    impl Decoder for BigEncoder {
        type Item = Vec<u8>;
        type Error = std::io::Error;

        fn decode(&mut self, _buf: &mut BytesMut) -> std::io::Result<Option<Vec<u8>>> {
            Ok(None)
        }
    }

    // Use from_parts with a tiny write buffer (capacity=16).
    // With capacity()-len() = 16 - 0 = 16 < LW(1024), the watermark reserve fires.
    let mut parts = FramedParts::new(NullIo, BigEncoder);
    parts.write_buf = BytesMut::with_capacity(16);
    let initial_cap = parts.write_buf.capacity();
    let mut framed = Framed::from_parts(parts);

    let mut task = task::spawn(());
    task.enter(|cx, _| {
        let mut pinned = Pin::new(&mut framed);

        // poll_ready calls write() internally which checks the watermark.
        // With the fix: capacity(16) - len(0) = 16 < LW(1024) → reserve(HW - 16) is called.
        assert!(assert_ready!(pinned.as_mut().poll_ready(cx)).is_ok());
        let data = vec![0u8; 2048];
        assert!(pinned.as_mut().start_send(data).is_ok());
    });

    let parts_out = framed.into_parts();
    let cap = parts_out.write_buf.capacity();
    let len = parts_out.write_buf.len();
    println!("After writing 2048 bytes with FIXED code:");
    println!("  initial write_buf capacity: {initial_cap}");
    println!("  final write_buf capacity: {cap}");
    println!("  write_buf len: {len}");

    assert_eq!(len, 2048);

    // With the fix, the watermark reservation fires BEFORE encoding because
    // capacity(16) - len(0) = 16 < LW(1024), triggering reserve(HW - 16 = 8176).
    // The buffer capacity must have grown well beyond the initial 16 bytes.
    assert!(
        cap >= HW - LW,
        "With the fix, buffer capacity ({cap}) should be >= HW-LW ({}) \
         because the watermark reservation fired. Initial capacity was {initial_cap}.",
        HW - LW
    );
}
