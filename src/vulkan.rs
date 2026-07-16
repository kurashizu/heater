//! Minimal headless Vulkan compute loader for thermal load generation.
//!
//! This module deliberately avoids `ash`'s built-in entry loader so that
//! the binary can run on any system with a Vulkan ICD installed (no SDK
//! needed). It loads `libvulkan.so.1` via dlopen, finds the first physical
//! device with a compute queue, creates a single compute queue, and
//! prepares a tiny compute pipeline that performs a memory-bound matrix
//! multiply on a tiny buffer (~16 KiB).

use ash::vk;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::sync::Arc;

/// Dynamically-loaded Vulkan entry points.
pub struct Entry {
    pub raw: ash::Entry,
}

impl Entry {
    pub fn load() -> Result<Self, String> {
        // Try a few common library names.
        let candidates = [
            "libvulkan.so.1",
            "libvulkan.so",
            "libMoltenVK.dylib",
            "vulkan-1.dll",
        ];
        let mut last_err = String::new();
        for name in &candidates {
            let cstr = CString::new(*name).unwrap();
            // SAFETY: dlopen returns NULL on failure; we always free on success.
            let handle = unsafe { libc::dlopen(cstr.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !handle.is_null() {
                // SAFETY: Vulkan entry-point signature is well-defined and stable.
                type PfnVkGetInstanceProcAddr = unsafe extern "system" fn(
                    instance: vk::Instance,
                    p_name: *const c_char,
                )
                    -> vk::PFN_vkVoidFunction;
                let proc_name = CString::new("vkGetInstanceProcAddr").unwrap();
                let get_proc: PfnVkGetInstanceProcAddr = unsafe {
                    let sym = libc::dlsym(handle, proc_name.as_ptr());
                    std::mem::transmute(sym)
                };
                let entry = unsafe {
                    ash::Entry::from_static_fn(ash::StaticFn {
                        get_instance_proc_addr: get_proc,
                    })
                };
                return Ok(Self { raw: entry });
            }
            last_err = format!("{name}: dlopen failed");
        }
        Err(format!("no Vulkan loader found ({last_err})"))
    }
}

/// A single physical device's compute context.
#[allow(dead_code)]
pub struct Device {
    pub entry: Arc<Entry>,
    pub instance: ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub queue_family: u32,
    pub cmd_pool: vk::CommandPool,
    /// Ring of command buffers and fences so we can keep the GPU queue
    /// busy without blocking on the controller thread. Index is
    /// monotonic; `in_flight` is the number of pending submits.
    pub cmd_buffers: Vec<vk::CommandBuffer>,
    pub fences: Vec<vk::Fence>,
    pub ring_index: usize,
    pub in_flight: usize,
    pub descriptor_pool: vk::DescriptorPool,
    pub descriptor_set: vk::DescriptorSet,
    pub pipeline: vk::Pipeline,
    pub pipeline_layout: vk::PipelineLayout,
    pub set_layout: vk::DescriptorSetLayout,
    pub ssb: vk::Buffer,
    pub counter: vk::Buffer,
    pub ssb_mem: vk::DeviceMemory,
    pub counter_mem: vk::DeviceMemory,
    pub buffer_size: vk::DeviceSize,
    /// Number of u32 elements in the SSBO (buffer_size / 4), passed to
    /// the shader as a push constant so the stride covers the full buffer.
    pub buffer_count: u32,
    /// Maximum number of workgroups we can dispatch (set to a value that
    /// guarantees full power draw on any modern discrete GPU; the actual
    /// dispatch size is scaled by the controller to modulate load).
    #[allow(dead_code)]
    pub max_groups: u32,
    #[allow(dead_code)]
    pub group_count_x: u32,
    #[allow(dead_code)]
    pub group_count_y: u32,
    #[allow(dead_code)]
    pub group_size: u32,
}

const RING_SIZE: usize = 16;

const COMPUTE_SHADER: &[u8] = include_bytes!("../shaders/heater.comp.spv");

impl Device {
    pub fn new(entry: Arc<Entry>) -> Result<Self, String> {
        // --- Instance ----------------------------------------------------------
        let app_name = CString::new("heater").unwrap();
        let eng_name = CString::new("heater").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(&eng_name)
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_2);

        let layer_names_raw: Vec<CString> = if std::env::var("HEATER_VK_VALIDATION").is_ok() {
            [CString::new("VK_LAYER_KHRONOS_validation").unwrap()].to_vec()
        } else {
            Vec::new()
        };
        let layer_names: Vec<*const c_char> = layer_names_raw.iter().map(|c| c.as_ptr()).collect();
        let ext_names_raw: Vec<CString> = [CString::new("VK_EXT_debug_utils").unwrap()].to_vec();
        let ext_names: Vec<*const c_char> = ext_names_raw.iter().map(|c| c.as_ptr()).collect();

        let create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layer_names)
            .enabled_extension_names(&ext_names);

        let instance = unsafe { entry.raw.create_instance(&create_info, None) }
            .map_err(|e| format!("vkCreateInstance failed: {e}"))?;

        // --- Pick first discrete GPU with a compute queue ----------------------
        let phys_devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("enumerate_physical_devices failed: {e}"))?;
        if phys_devices.is_empty() {
            return Err("no Vulkan physical devices found".into());
        }
        let mut chosen: Option<(vk::PhysicalDevice, u32)> = None;
        for &pd in &phys_devices {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            let fams = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            for (i, fam) in fams.iter().enumerate() {
                if fam.queue_flags.contains(vk::QueueFlags::COMPUTE) {
                    eprintln!(
                        "[vulkan] using device: {name} (driver {}, api {})",
                        props.driver_version, props.api_version
                    );
                    chosen = Some((pd, i as u32));
                    break;
                }
            }
            if chosen.is_some() {
                break;
            }
        }
        let (physical, queue_family) =
            chosen.ok_or_else(|| "no Vulkan device with a compute queue".to_string())?;

        // --- Logical device & queue -------------------------------------------
        let queue_priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&queue_priorities);
        let device_features = vk::PhysicalDeviceFeatures::default();
        let dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_info))
            .enabled_features(&device_features);
        let device = unsafe { instance.create_device(physical, &dev_info, None) }
            .map_err(|e| format!("create_device failed: {e}"))?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };

        // --- Buffers (~16 KiB + 4 B) ------------------------------------------
        // One read/write SSBO that the shader thrashes, plus a 16-byte
        // counter buffer that we use as an atomic-anchor so the
        // compiler can't DCE the shader body.
        let buffer_size: vk::DeviceSize = 1024 * 1024; // 1 MiB
        let counter_size: vk::DeviceSize = 16; // one u32 + padding
        let buf_create =
            |size: vk::DeviceSize, usage: vk::BufferUsageFlags| -> Result<vk::Buffer, String> {
                let info = vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE);
                unsafe { device.create_buffer(&info, None) }
                    .map_err(|e| format!("create_buffer failed: {e}"))
            };
        let buffer_ssb = buf_create(buffer_size, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        let buffer_counter = buf_create(counter_size, vk::BufferUsageFlags::STORAGE_BUFFER)?;

        let mem_reqs_ssb = unsafe { device.get_buffer_memory_requirements(buffer_ssb) };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical) };
        let mem_type = (0..mem_props.memory_type_count)
            .find(|i| {
                (mem_reqs_ssb.memory_type_bits & (1 << i)) != 0
                    && (mem_props.memory_types[*i as usize].property_flags
                        & vk::MemoryPropertyFlags::HOST_VISIBLE)
                        == vk::MemoryPropertyFlags::HOST_VISIBLE
            })
            .ok_or_else(|| "no host-visible memory type".to_string())?;
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_reqs_ssb.size)
            .memory_type_index(mem_type);
        let ssb_mem = unsafe { device.allocate_memory(&alloc_info, None) }
            .map_err(|e| format!("allocate_memory failed: {e}"))?;
        let counter_mem = unsafe { device.allocate_memory(&alloc_info, None) }
            .map_err(|e| format!("allocate_memory failed: {e}"))?;
        unsafe { device.bind_buffer_memory(buffer_ssb, ssb_mem, 0) }
            .map_err(|e| format!("bind_buffer_memory failed: {e}"))?;
        unsafe { device.bind_buffer_memory(buffer_counter, counter_mem, 0) }
            .map_err(|e| format!("bind_buffer_memory failed: {e}"))?;

        // Pre-fill the SSB with deterministic data so the shader does
        // meaningful work on every dispatch.
        unsafe {
            let mapped = device
                .map_memory(ssb_mem, 0, buffer_size, vk::MemoryMapFlags::empty())
                .map_err(|e| format!("map_memory failed: {e}"))?;
            let slice =
                std::slice::from_raw_parts_mut(mapped as *mut u32, (buffer_size / 4) as usize);
            for (i, v) in slice.iter_mut().enumerate() {
                *v = (i as u32).wrapping_mul(2654435761);
            }
            device.unmap_memory(ssb_mem);
        }

        // --- Descriptor set ----------------------------------------------------
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 2,
        }];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&pool_sizes)
            .max_sets(1);
        let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info, None) }
            .map_err(|e| format!("create_descriptor_pool failed: {e}"))?;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let set_layout = unsafe { device.create_descriptor_set_layout(&layout_info, None) }
            .map_err(|e| format!("create_descriptor_set_layout failed: {e}"))?;
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(std::slice::from_ref(&set_layout));
        let descriptor_set = unsafe { device.allocate_descriptor_sets(&alloc_info) }
            .map_err(|e| format!("allocate_descriptor_sets failed: {e}"))?[0];
        let ssb_info = vk::DescriptorBufferInfo::default()
            .buffer(buffer_ssb)
            .offset(0)
            .range(buffer_size);
        let counter_info = vk::DescriptorBufferInfo::default()
            .buffer(buffer_counter)
            .offset(0)
            .range(counter_size);
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_set)
                .dst_binding(0)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&ssb_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_set)
                .dst_binding(1)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&counter_info)),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };

        // --- Pipeline ----------------------------------------------------------
        let module_info =
            vk::ShaderModuleCreateInfo::default().code(bytemuck_like_u32(COMPUTE_SHADER));
        let module = unsafe { device.create_shader_module(&module_info, None) }
            .map_err(|e| format!("create_shader_module failed: {e}"))?;
        let entry_point = CString::new("main").unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&entry_point);
        let push_const_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(8); // inner_iters (u32) + buffer_count (u32)
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&set_layout))
            .push_constant_ranges(std::slice::from_ref(&push_const_range));
        let pipeline_layout = unsafe { device.create_pipeline_layout(&layout_info, None) }
            .map_err(|e| format!("create_pipeline_layout failed: {e}"))?;
        let pipeline_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout);
        let pipeline = unsafe {
            device.create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
        }
        .map_err(|(_, e)| format!("create_compute_pipelines failed: {e}"))?[0];
        unsafe { device.destroy_shader_module(module, None) };

        // --- Command buffer ring ----------------------------------------------
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let cmd_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|e| format!("create_command_pool failed: {e}"))?;
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(RING_SIZE as u32);
        let cmd_buffers = unsafe { device.allocate_command_buffers(&alloc_info) }
            .map_err(|e| format!("allocate_command_buffers failed: {e}"))?;
        let mut fences = Vec::with_capacity(RING_SIZE);
        for _ in 0..RING_SIZE {
            let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
            let f = unsafe { device.create_fence(&fence_info, None) }
                .map_err(|e| format!("create_fence failed: {e}"))?;
            fences.push(f);
        }

        // Determine a safe upper bound for dispatch: query the device's
        // maxComputeWorkGroupCount and clamp to something sensible so we
        // don't dispatch billions of empty groups.
        let max_groups;
        let group_size: u32 = 64;
        unsafe {
            let mut count = vk::PhysicalDeviceMaintenance3Properties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut count);
            instance.get_physical_device_properties2(physical, &mut props2);
            let lim = props2.properties.limits;
            // Use min across the X dim of maxComputeWorkGroupCount[0] and a
            // generous safety cap. A typical discrete GPU can dispatch
            // 65535 workgroups per dim, which is more than enough for our
            // heater; we cap at 4096 by default to keep things sane.
            let raw = lim.max_compute_work_group_count[0]
                .min(lim.max_compute_work_group_count[1])
                .min(lim.max_compute_work_group_count[2]);
            // Enough workgroups to cover every compute unit on
            // essentially any discrete GPU with several waves each,
            // so occupancy (and therefore power draw) isn't left on
            // the table on larger GPUs. 4096 groups * 64 threads =
            // 262,144 threads in flight per dispatch.
            max_groups = raw.min(4096).max(1);
        }
        let group_count_x = max_groups;
        let group_count_y = 1;

        Ok(Self {
            entry,
            instance,
            physical,
            device,
            queue,
            queue_family,
            cmd_pool,
            cmd_buffers,
            fences,
            ring_index: 0,
            in_flight: 0,
            descriptor_pool,
            descriptor_set,
            pipeline,
            pipeline_layout,
            set_layout,
            ssb: buffer_ssb,
            counter: buffer_counter,
            ssb_mem,
            counter_mem,
            buffer_size,
            buffer_count: (buffer_size / 4) as u32,
            max_groups,
            group_count_x,
            group_count_y,
            group_size,
        })
    }

    /// Set the load in [0.0, 1.0]; modulates how many workgroups we
    /// dispatch on the next run(). A floor of one group keeps the
    /// pipeline "warm" so the dispatch loop is cheaper when load is low.
    pub fn set_load(&mut self, load: f32) {
        let l = load.clamp(0.0, 1.0);
        let n = ((self.max_groups as f32) * l).round() as u32;
        self.group_count_x = n.max(if l > 0.0 { 1 } else { 0 });
    }

    /// Run the compute shader with the currently-configured dispatch size.
    /// The shader uses a push constant to run an inner loop of N steps so
    /// even one workgroup can drive the GPU hot if N is large enough.
    ///
    /// We submit into a ring buffer of command buffers and fences so that
    /// the GPU queue always has pending work, regardless of how often the
    /// controller calls us. When the ring is full we wait on the oldest
    /// fence before reusing its slot; this bounds memory and prevents the
    /// driver from being flooded with work.
    pub fn run(&mut self, inner_iters: u32) -> Result<(), String> {
        // Block until a ring slot is free.
        if self.in_flight == RING_SIZE {
            let oldest = self.ring_index; // fence for slot we are about to overwrite
            unsafe {
                self.device
                    .wait_for_fences(&[self.fences[oldest]], true, 2_000_000_000)
                    .map_err(|e| format!("wait_for_fences failed: {e}"))?;
                self.device.reset_fences(&[self.fences[oldest]]).ok();
            }
            self.in_flight -= 1;
        }
        let slot = self.ring_index;
        let cmd = self.cmd_buffers[slot];
        let fence = self.fences[slot];
        unsafe {
            self.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer failed: {e}"))?;
            let info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(cmd, &info)
                .map_err(|e| format!("begin_command_buffer failed: {e}"))?;
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[self.descriptor_set],
                &[],
            );
            let mut pc_bytes = [0u8; 8];
            pc_bytes[0..4].copy_from_slice(&inner_iters.to_le_bytes());
            pc_bytes[4..8].copy_from_slice(&self.buffer_count.to_le_bytes());
            self.device.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &pc_bytes,
            );
            if self.group_count_x > 0 {
                self.device
                    .cmd_dispatch(cmd, self.group_count_x, self.group_count_y, 1);
            }
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer failed: {e}"))?;
            let cmd_bufs = [cmd];
            let submit_info = vk::SubmitInfo::default().command_buffers(&cmd_bufs);
            self.device
                .queue_submit(self.queue, &[submit_info], fence)
                .map_err(|e| format!("queue_submit failed: {e}"))?;
        }
        self.ring_index = (self.ring_index + 1) % RING_SIZE;
        self.in_flight += 1;
        Ok(())
    }

    /// Wait for any pending work to finish and tear everything down.
    pub fn destroy(&self) {
        unsafe {
            self.device.device_wait_idle().ok();
            self.device.destroy_pipeline(self.pipeline, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.set_layout, None);
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            for &f in &self.fences {
                self.device.destroy_fence(f, None);
            }
            self.device.destroy_buffer(self.ssb, None);
            self.device.destroy_buffer(self.counter, None);
            self.device.free_memory(self.ssb_mem, None);
            self.device.free_memory(self.counter_mem, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Convert a SPIR-V binary (words of u32) to the `&[u32]` form ash needs.
/// We use `std::slice::from_raw_parts` after a length-in-bytes / 4 cast.
fn bytemuck_like_u32(bytes: &[u8]) -> &[u32] {
    assert!(bytes.len() % 4 == 0, "SPIR-V must be 4-byte aligned");
    // SAFETY: SPIR-V is a stream of u32 words.
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u32, bytes.len() / 4) }
}

// Reserved for future debug-messenger wiring; ash 0.38 takes the entry
// statically so we keep the helper here for reference.
// #[allow(dead_code)]
// fn _silence_debug_unused() -> debug_utils::Instance { todo!() }
