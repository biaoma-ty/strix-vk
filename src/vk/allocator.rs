use anyhow::{anyhow, Context, Result};
use ash::vk;
use std::ptr::NonNull;
use std::slice;

use super::VkContext;

/// Zero-copy UMA buffer backed by DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT memory (Type2 on gfx1151)
/// with a 64-bit GPU Buffer Device Address (BDA) for descriptorless shader access.
pub struct UmaBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    pub bda: u64,
    pub mapped: NonNull<u8>,
}

impl UmaBuffer {
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.mapped.as_ptr(), self.size as usize) }
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        unsafe { slice::from_raw_parts_mut(self.mapped.as_ptr(), self.size as usize) }
    }

    pub fn as_slice<T: bytemuck::Pod>(&self) -> &[T] {
        bytemuck::cast_slice(self.as_bytes())
    }

    pub fn as_slice_mut<T: bytemuck::Pod>(&mut self) -> &mut [T] {
        bytemuck::cast_slice_mut(self.as_bytes_mut())
    }

    pub fn destroy(self, device: &ash::Device) {
        unsafe {
            device.unmap_memory(self.memory);
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

#[allow(dead_code)]
pub struct UmaAllocator {
    zero_copy_mem_type: u32,
    host_cached_mem_type: Option<u32>,
    max_single_alloc: u64,
}

impl UmaAllocator {
    pub fn new(ctx: &VkContext) -> Result<Self> {
        let mp = &ctx.mem_props;
        let count = mp.memory_type_count as usize;

        // Prefer DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT without AMD uncached flags
        let want = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;

        let zero_copy_mem_type = (0..count)
            .find(|&i| {
                let flags = mp.memory_types[i].property_flags;
                flags == want
            })
            .or_else(|| {
                (0..count).find(|&i| mp.memory_types[i].property_flags.contains(want))
            })
            .ok_or_else(|| anyhow!("No DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT UMA memory type found"))?
            as u32;

        let want_cached = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        let host_cached_mem_type = (0..count)
            .find(|&i| mp.memory_types[i].property_flags == want_cached)
            .map(|i| i as u32);

        let max_single_alloc = ctx
            .summary
            .max_buffer_size
            .min(ctx.summary.max_memory_allocation_size);

        Ok(Self {
            zero_copy_mem_type,
            host_cached_mem_type,
            max_single_alloc,
        })
    }

    pub fn zero_copy_mem_type(&self) -> u32 {
        self.zero_copy_mem_type
    }

    pub fn max_single_alloc(&self) -> u64 {
        self.max_single_alloc
    }

    /// Allocate a zero-copy UMA buffer (GPU-resident + directly CPU-writable) with BDA enabled.
    pub fn alloc_zero_copy(&self, ctx: &VkContext, size: u64) -> Result<UmaBuffer> {
        self.alloc_with_type(ctx, size, self.zero_copy_mem_type)
    }

    /// Allocate on HOST_CACHED heap (same 236 GB/s GPU speed on Max+ 395, faster CPU reads).
    #[allow(dead_code)]
    pub fn alloc_host_cached(&self, ctx: &VkContext, size: u64) -> Result<UmaBuffer> {
        let mt = self.host_cached_mem_type.unwrap_or(self.zero_copy_mem_type);
        self.alloc_with_type(ctx, size, mt)
    }

    fn alloc_with_type(&self, ctx: &VkContext, size: u64, mem_type: u32) -> Result<UmaBuffer> {
        let aligned_size = ((size + 255) / 256) * 256;
        if aligned_size > self.max_single_alloc {
            return Err(anyhow!(
                "Requested {} bytes exceeds Vulkan single-buffer limit {} bytes (use chunked BDA allocation)",
                aligned_size,
                self.max_single_alloc
            ));
        }

        let bci = vk::BufferCreateInfo::default()
            .size(aligned_size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::INDIRECT_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let buffer = unsafe {
            ctx.device
                .create_buffer(&bci, None)
                .context("vkCreateBuffer failed")?
        };
        let req = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        if (req.memory_type_bits & (1u32 << mem_type)) == 0 {
            unsafe { ctx.device.destroy_buffer(buffer, None) };
            return Err(anyhow!(
                "Memory type {} incompatible with buffer requirements (bits=0x{:x})",
                mem_type,
                req.memory_type_bits
            ));
        }

        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut prio_info = vk::MemoryPriorityAllocateInfoEXT::default().priority(1.0);
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type)
            .push_next(&mut flags_info);
        if ctx.summary.has_memory_priority && mem_type == self.zero_copy_mem_type {
            alloc_info = alloc_info.push_next(&mut prio_info);
        }

        let memory = match unsafe { ctx.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                return Err(anyhow!(
                    "vkAllocateMemory({:.2} MiB, type={}) failed: {:?}",
                    req.size as f64 / (1024.0 * 1024.0),
                    mem_type,
                    e
                ));
            }
        };

        unsafe {
            ctx.device.bind_buffer_memory(buffer, memory, 0)?;
        }

        let bda_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let bda = unsafe { ctx.device.get_buffer_device_address(&bda_info) };

        let ptr = unsafe {
            ctx.device
                .map_memory(memory, 0, aligned_size, vk::MemoryMapFlags::empty())
                .context("vkMapMemory failed")?
        };
        let mapped = NonNull::new(ptr as *mut u8)
            .ok_or_else(|| anyhow!("vkMapMemory returned null"))?;

        Ok(UmaBuffer {
            buffer,
            memory,
            size: aligned_size,
            bda,
            mapped,
        })
    }
}
