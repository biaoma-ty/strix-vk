use anyhow::{anyhow, Context, Result};
use ash::vk;
use std::ffi::{CStr, CString};

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct DeviceSummary {
    pub name: String,
    pub api_version: u32,
    pub driver_info: String,
    pub timestamp_period_ns: f64,
    pub max_shared_mem_bytes: u32,
    pub max_push_constants_bytes: u32,
    pub max_storage_buffer_range: u32,
    pub max_buffer_size: u64,
    pub max_memory_allocation_size: u64,
    pub default_subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub compute_queue_family: u32,
    pub coopmat_fp16_fp32_16x16x16: bool,
    pub coopmat_count: usize,
}

pub struct VkContext {
    pub _entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub compute_queue_family: u32,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub summary: DeviceSummary,
}

impl VkContext {
    pub fn new() -> Result<Self> {
        let entry = unsafe { ash::Entry::load().context("Failed to load vulkan-1.dll")? };

        let app_name = CString::new("strix-vk")?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .engine_name(&app_name)
            .api_version(vk::API_VERSION_1_3);

        let inst_ci = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe {
            entry
                .create_instance(&inst_ci, None)
                .context("vkCreateInstance failed")?
        };

        let phys_devices = unsafe { instance.enumerate_physical_devices()? };
        if phys_devices.is_empty() {
            return Err(anyhow!("No Vulkan physical devices found"));
        }

        // Prefer AMD integrated/discrete GPU (vendor 0x1002), else first device
        let physical_device = phys_devices
            .iter()
            .copied()
            .find(|&p| {
                let props = unsafe { instance.get_physical_device_properties(p) };
                props.vendor_id == 0x1002
            })
            .unwrap_or(phys_devices[0]);

        // Query Vulkan 1.1/1.2/1.3 properties
        let mut driver_props = vk::PhysicalDeviceDriverProperties::default();
        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut sg_ctrl_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut maint3_props = vk::PhysicalDeviceMaintenance3Properties::default();
        let mut maint4_props = vk::PhysicalDeviceMaintenance4Properties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut driver_props)
            .push_next(&mut subgroup_props)
            .push_next(&mut sg_ctrl_props)
            .push_next(&mut maint3_props)
            .push_next(&mut maint4_props);
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };

        let props = props2.properties;
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let driver_info = unsafe { CStr::from_ptr(driver_props.driver_info.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        // Enumerate cooperative matrix properties
        let coop_inst = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
        let coopmat_props = unsafe {
            coop_inst
                .get_physical_device_cooperative_matrix_properties(physical_device)
                .unwrap_or_default()
        };
        let coopmat_fp16_fp32_16x16x16 = coopmat_props.iter().any(|p| {
            p.m_size == 16
                && p.n_size == 16
                && p.k_size == 16
                && p.a_type == vk::ComponentTypeKHR::FLOAT16
                && p.b_type == vk::ComponentTypeKHR::FLOAT16
                && p.c_type == vk::ComponentTypeKHR::FLOAT32
                && p.result_type == vk::ComponentTypeKHR::FLOAT32
                && p.scope == vk::ScopeKHR::SUBGROUP
        });

        // Pick dedicated Async Compute queue family if present, else any COMPUTE queue
        let qf_props = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let compute_queue_family = qf_props
            .iter()
            .enumerate()
            .find(|(_, q)| {
                q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                    && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                    && q.timestamp_valid_bits > 0
            })
            .or_else(|| {
                qf_props
                    .iter()
                    .enumerate()
                    .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            })
            .map(|(i, _)| i as u32)
            .ok_or_else(|| anyhow!("No compute queue family found"))?;

        let priorities = [1.0f32];
        let queue_ci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(compute_queue_family)
            .queue_priorities(&priorities)];

        let dev_exts = [ash::khr::cooperative_matrix::NAME.as_ptr()];

        let mut f11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .shader_float16(true)
            .shader_int8(true)
            .storage_buffer8_bit_access(true)
            .vulkan_memory_model(true)
            .vulkan_memory_model_device_scope(true)
            .buffer_device_address(true)
            .scalar_block_layout(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .subgroup_size_control(true)
            .compute_full_subgroups(true)
            .synchronization2(true)
            .maintenance4(true);
        let mut f_coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default()
            .cooperative_matrix(true);
        let mut f_core = vk::PhysicalDeviceFeatures::default();
        f_core.shader_int16 = vk::TRUE;
        f_core.shader_int64 = vk::TRUE;

        let dev_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_ci)
            .enabled_extension_names(&dev_exts)
            .enabled_features(&f_core)
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13)
            .push_next(&mut f_coop);

        let device = unsafe {
            instance
                .create_device(physical_device, &dev_ci, None)
                .context("vkCreateDevice failed")?
        };
        let queue = unsafe { device.get_device_queue(compute_queue_family, 0) };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };

        let summary = DeviceSummary {
            name,
            api_version: props.api_version,
            driver_info,
            timestamp_period_ns: props.limits.timestamp_period as f64,
            max_shared_mem_bytes: props.limits.max_compute_shared_memory_size,
            max_push_constants_bytes: props.limits.max_push_constants_size,
            max_storage_buffer_range: props.limits.max_storage_buffer_range,
            max_buffer_size: maint4_props.max_buffer_size,
            max_memory_allocation_size: maint3_props.max_memory_allocation_size,
            default_subgroup_size: subgroup_props.subgroup_size,
            min_subgroup_size: sg_ctrl_props.min_subgroup_size,
            max_subgroup_size: sg_ctrl_props.max_subgroup_size,
            compute_queue_family,
            coopmat_fp16_fp32_16x16x16,
            coopmat_count: coopmat_props.len(),
        };

        Ok(Self {
            _entry: entry,
            instance,
            physical_device,
            device,
            queue,
            compute_queue_family,
            mem_props,
            summary,
        })
    }

    pub fn query_memory_budget(&self) -> Vec<(usize, u64, u64, u64, bool)> {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut mp2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.physical_device, &mut mp2);
        }
        let count = mp2.memory_properties.memory_heap_count as usize;
        (0..count)
            .map(|i| {
                let h = mp2.memory_properties.memory_heaps[i];
                let dev_local = h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
                (i, h.size, budget.heap_budget[i], budget.heap_usage[i], dev_local)
            })
            .collect()
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
