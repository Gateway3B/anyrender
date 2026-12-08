//! How long the GPU takes to draw a frame (feature `log_frame_times`).
//!
//! The CPU-side phases say nothing about the GPU, which on a phone can be what
//! limits the frame rate. Timestamps written before and after the frame's
//! commands are read back a frame or two later and printed as `gpu: N ms`.
//! Needs `TIMESTAMP_QUERY_INSIDE_ENCODERS`; without it nothing is printed.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use wgpu::{
    Buffer, BufferDescriptor, BufferUsages, CommandEncoder, Device, Features, MapMode, QuerySet,
    QuerySetDescriptor, QueryType, Queue,
};

const IDLE: u8 = 0;
const MAPPING: u8 = 1;
const MAPPED: u8 = 2;

pub(crate) struct GpuTimer {
    queries: QuerySet,
    resolved: Buffer,
    readback: Buffer,
    state: Arc<AtomicU8>,
    /// Whether this frame's timestamps are being written.
    writing: bool,
    period_ns: f32,
}

impl GpuTimer {
    pub(crate) fn new(device: &Device, queue: &Queue) -> Option<Self> {
        if !device
            .features()
            .contains(Features::TIMESTAMP_QUERY | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)
        {
            println!("gpu: timestamps not supported, no GPU times");
            return None;
        }
        let queries = device.create_query_set(&QuerySetDescriptor {
            label: Some("frame time"),
            ty: QueryType::Timestamp,
            count: 3,
        });
        let resolved = device.create_buffer(&BufferDescriptor {
            label: Some("frame time resolve"),
            size: 24,
            usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&BufferDescriptor {
            label: Some("frame time readback"),
            size: 24,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Some(Self {
            queries,
            resolved,
            readback,
            state: Arc::new(AtomicU8::new(IDLE)),
            writing: false,
            period_ns: queue.get_timestamp_period(),
        })
    }

    /// Before the frame's commands. Prints the last measurement if it has come back.
    pub(crate) fn begin(&mut self, encoder: &mut CommandEncoder) {
        if self.state.load(Ordering::Acquire) == MAPPED {
            if let Ok(data) = self.readback.slice(..).get_mapped_range() {
                let bytes: &[u8] = &data;
                let at = |i: usize| u64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap());
                let ms = |a: u64, b: u64| b.saturating_sub(a) as f64 * self.period_ns as f64 / 1e6;
                let (start, moved, end) = (at(0), at(1), at(2));
                println!(
                    "gpu: {:.1}ms (shift {:.1}, draw {:.1})",
                    ms(start, end),
                    ms(start, moved),
                    ms(moved, end)
                );
            }
            self.readback.unmap();
            self.state.store(IDLE, Ordering::Release);
        }
        self.writing = self.state.load(Ordering::Acquire) == IDLE;
        if self.writing {
            encoder.write_timestamp(&self.queries, 0);
        }
    }

    /// After a scroll's move of the kept frame (or where it would be), before the frame
    /// is drawn.
    pub(crate) fn shifted(&mut self, encoder: &mut CommandEncoder) {
        if self.writing {
            encoder.write_timestamp(&self.queries, 1);
        }
    }

    /// After the frame's commands.
    pub(crate) fn end(&mut self, encoder: &mut CommandEncoder) {
        if !self.writing {
            return;
        }
        encoder.write_timestamp(&self.queries, 2);
        encoder.resolve_query_set(&self.queries, 0..3, &self.resolved, 0);
        encoder.copy_buffer_to_buffer(&self.resolved, 0, &self.readback, 0, 24);
    }

    /// After the frame was submitted.
    pub(crate) fn submitted(&mut self) {
        if !self.writing {
            return;
        }
        self.writing = false;
        self.state.store(MAPPING, Ordering::Release);
        let state = self.state.clone();
        self.readback
            .slice(..)
            .map_async(MapMode::Read, move |result| {
                state.store(
                    if result.is_ok() { MAPPED } else { IDLE },
                    Ordering::Release,
                );
            });
    }
}
