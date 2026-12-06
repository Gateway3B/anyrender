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
            count: 2,
        });
        let resolved = device.create_buffer(&BufferDescriptor {
            label: Some("frame time resolve"),
            size: 16,
            usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&BufferDescriptor {
            label: Some("frame time readback"),
            size: 16,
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
                let start = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
                let end = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
                let ms = end.saturating_sub(start) as f64 * self.period_ns as f64 / 1e6;
                println!("gpu: {ms:.1}ms");
            }
            self.readback.unmap();
            self.state.store(IDLE, Ordering::Release);
        }
        self.writing = self.state.load(Ordering::Acquire) == IDLE;
        if self.writing {
            encoder.write_timestamp(&self.queries, 0);
        }
    }

    /// After the frame's commands.
    pub(crate) fn end(&mut self, encoder: &mut CommandEncoder) {
        if !self.writing {
            return;
        }
        encoder.write_timestamp(&self.queries, 1);
        encoder.resolve_query_set(&self.queries, 0..2, &self.resolved, 0);
        encoder.copy_buffer_to_buffer(&self.resolved, 0, &self.readback, 0, 16);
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
