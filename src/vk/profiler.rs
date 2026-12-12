use anyhow::{Context, Result};
use ash::vk;

use super::{ComputePipeline, VkContext};

pub struct GpuProfiler {
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    fence: vk::Fence,
    ts_period_ns: f64,
}

impl GpuProfiler {
    pub fn new(ctx: &VkContext) -> Result<Self> {
        let cpci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(ctx.compute_queue_family);
        let cmd_pool = unsafe { ctx.device.create_command_pool(&cpci, None)? };

        let cbai = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd_buf = unsafe { ctx.device.allocate_command_buffers(&cbai)?[0] };

        let qpci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(2);
        let query_pool = unsafe { ctx.device.create_query_pool(&qpci, None)? };

        let fci = vk::FenceCreateInfo::default();
        let fence = unsafe { ctx.device.create_fence(&fci, None)? };

        Ok(Self {
            cmd_pool,
            cmd_buf,
            query_pool,
            fence,
            ts_period_ns: ctx.summary.timestamp_period_ns,
        })
    }

    /// Execute a single compute dispatch and return elapsed GPU time in seconds (hardware timestamps).
    pub fn dispatch_timed<P: bytemuck::Pod>(
        &self,
        ctx: &VkContext,
        pipe: &ComputePipeline,
        push: &P,
        groups: [u32; 3],
    ) -> Result<f64> {
        self.record_and_run_timed(ctx, |dev, cb| unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            dev.cmd_push_constants(
                cb,
                pipe.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(push),
            );
            dev.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
        })
    }

    /// Record arbitrary GPU commands into a single Command Buffer, submit once, and return GPU seconds.
    pub fn record_and_run_timed<F>(&self, ctx: &VkContext, record_fn: F) -> Result<f64>
    where
        F: FnOnce(&ash::Device, vk::CommandBuffer),
    {
        let dev = &ctx.device;
        unsafe {
            dev.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())?;
            let bi = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            dev.begin_command_buffer(self.cmd_buf, &bi)?;
            dev.cmd_reset_query_pool(self.cmd_buf, self.query_pool, 0, 2);
            dev.cmd_write_timestamp(
                self.cmd_buf,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                self.query_pool,
                0,
            );

            record_fn(dev, self.cmd_buf);

            dev.cmd_write_timestamp(
                self.cmd_buf,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.query_pool,
                1,
            );
            dev.end_command_buffer(self.cmd_buf)?;

            dev.reset_fences(&[self.fence])?;
            let cbs = [self.cmd_buf];
            let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
            dev.queue_submit(ctx.queue, &si, self.fence)
                .context("vkQueueSubmit failed")?;
            dev.wait_for_fences(&[self.fence], true, 15_000_000_000)
                .context("vkWaitForFences failed (check WDDM TDR if >2s)")?;

            let mut ts = [0u64; 2];
            dev.get_query_pool_results(
                self.query_pool,
                0,
                &mut ts,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
            Ok(((ts[1].saturating_sub(ts[0])) as f64) * self.ts_period_ns * 1e-9)
        }
    }

    pub fn insert_compute_barrier(dev: &ash::Device, cb: vk::CommandBuffer) {
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    pub fn insert_compute_to_indirect_barrier(dev: &ash::Device, cb: vk::CommandBuffer) {
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::INDIRECT_COMMAND_READ
                    | vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE,
            )];
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::DRAW_INDIRECT | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    pub fn insert_transfer_to_compute_barrier(dev: &ash::Device, cb: vk::CommandBuffer) {
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    pub fn destroy(self, device: &ash::Device) {
        unsafe {
            device.destroy_fence(self.fence, None);
            device.destroy_query_pool(self.query_pool, None);
            device.destroy_command_pool(self.cmd_pool, None);
        }
    }
}
