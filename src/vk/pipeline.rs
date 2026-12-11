use anyhow::{anyhow, Context, Result};
use ash::vk;
use std::ffi::CString;

use super::VkContext;

/// Descriptorless BDA + Push-Constant compute pipeline with explicit subgroup size control.
#[allow(dead_code)]
pub struct ComputePipeline {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub module: vk::ShaderModule,
    pub push_constant_size: u32,
}

impl ComputePipeline {
    pub fn from_spv_bytes(
        ctx: &VkContext,
        spv_bytes: &[u8],
        push_constant_size: u32,
        required_subgroup_size: Option<u32>,
    ) -> Result<Self> {
        Self::from_spv_with_spec(ctx, spv_bytes, push_constant_size, required_subgroup_size, None)
    }

    pub fn from_spv_with_spec(
        ctx: &VkContext,
        spv_bytes: &[u8],
        push_constant_size: u32,
        required_subgroup_size: Option<u32>,
        spec_id0_u32: Option<u32>,
    ) -> Result<Self> {
        let mut specs = Vec::new();
        if let Some(v) = spec_id0_u32 {
            specs.push((0u32, v));
        }
        Self::from_spv_with_specs(ctx, spv_bytes, push_constant_size, required_subgroup_size, &specs)
    }

    pub fn from_spv_with_specs(
        ctx: &VkContext,
        spv_bytes: &[u8],
        push_constant_size: u32,
        required_subgroup_size: Option<u32>,
        specs: &[(u32, u32)],
    ) -> Result<Self> {
        if spv_bytes.len() % 4 != 0 {
            return Err(anyhow!("SPIR-V byte length must be a multiple of 4"));
        }
        let words: Vec<u32> = spv_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let smci = vk::ShaderModuleCreateInfo::default().code(&words);
        let module = unsafe {
            ctx.device
                .create_shader_module(&smci, None)
                .context("vkCreateShaderModule failed")?
        };

        let pc_ranges = if push_constant_size > 0 {
            vec![vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(push_constant_size)]
        } else {
            vec![]
        };

        let plci = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc_ranges);
        let layout = unsafe {
            ctx.device
                .create_pipeline_layout(&plci, None)
                .context("vkCreatePipelineLayout failed")?
        };

        let entry_name = CString::new("main")?;
        let mut req_sg_info = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(required_subgroup_size.unwrap_or(32));

        let mut spec_bytes: Vec<u8> = Vec::with_capacity(specs.len() * 4);
        let mut spec_map: Vec<vk::SpecializationMapEntry> = Vec::with_capacity(specs.len());
        for &(id, val) in specs {
            let off = spec_bytes.len() as u32;
            spec_bytes.extend_from_slice(&val.to_le_bytes());
            spec_map.push(
                vk::SpecializationMapEntry::default()
                    .constant_id(id)
                    .offset(off)
                    .size(4),
            );
        }
        let spec_info = vk::SpecializationInfo::default()
            .map_entries(&spec_map)
            .data(&spec_bytes);

        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&entry_name);

        if !specs.is_empty() {
            stage = stage.specialization_info(&spec_info);
        }

        if required_subgroup_size.is_some() {
            stage = stage
                .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                .push_next(&mut req_sg_info);
        }

        let cpci = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)];

        let pipelines = unsafe {
            ctx.device
                .create_compute_pipelines(vk::PipelineCache::null(), &cpci, None)
                .map_err(|(_, e)| anyhow!("vkCreateComputePipelines failed: {:?}", e))?
        };

        Ok(Self {
            pipeline: pipelines[0],
            layout,
            module,
            push_constant_size,
        })
    }

    pub fn destroy(self, device: &ash::Device) {
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
        }
    }
}
