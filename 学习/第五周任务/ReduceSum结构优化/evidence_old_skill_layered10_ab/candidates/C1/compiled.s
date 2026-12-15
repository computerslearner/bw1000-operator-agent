	.text
	.amdgcn_target "amdgcn-amd-amdhsa--gfx936:sramecc+"
	.section	.text._Z26hip_reduce_sum_fp32_kernelILi1024ELi4ELb1EEvPKfPfll,#alloc,#execinstr
	.protected	_Z26hip_reduce_sum_fp32_kernelILi1024ELi4ELb1EEvPKfPfll ; -- Begin function _Z26hip_reduce_sum_fp32_kernelILi1024ELi4ELb1EEvPKfPfll
	.globl	_Z26hip_reduce_sum_fp32_kernelILi1024ELi4ELb1EEvPKfPfll
	.p2align	8
	.type	_Z26hip_reduce_sum_fp32_kernelILi1024ELi4ELb1EEvPKfPfll,@function
_Z26hip_reduce_sum_fp32_kernelILi1024ELi4ELb1EEvPKfPfll: ; @_Z26hip_reduce_sum_fp32_kernelILi1024ELi4ELb1EEvPKfPfll
; %bb.0:
	s_load_dwordx4 s[0:3], s[4:5], 0x10
	s_mov_b32 s7, 0
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v1, s0
	v_mov_b32_e32 v2, s1
	v_cmp_ge_i64_e32 vcc, s[6:7], v[1:2]
	s_cbranch_vccnz .LBB0_20
; %bb.1:
	s_load_dwordx2 s[14:15], s[4:5], 0x0
	s_mul_i32 s0, s6, s3
	s_mul_hi_u32 s1, s6, s2
	s_add_i32 s1, s1, s0
	s_mul_i32 s0, s6, s2
	s_lshl_b64 s[18:19], s[0:1], 2
	s_waitcnt lgkmcnt(0)
	s_add_u32 s8, s14, s18
	s_addc_u32 s9, s15, s19
	s_bfe_u32 s0, s8, 0x20002
	s_sub_u32 s10, 4, s0
	s_subb_u32 s1, 0, 0
	s_cmp_lg_u32 s0, 0
	s_cselect_b32 s1, s1, 0
	s_cselect_b32 s0, s10, 0
	v_mov_b64_e32 v[1:2], s[2:3]
	v_cmp_lt_i64_e32 vcc, s[0:1], v[1:2]
	v_mov_b32_e32 v1, 0
	s_and_b64 s[10:11], vcc, exec
	s_cselect_b32 s11, s1, s3
	s_cselect_b32 s10, s0, s2
	v_cmp_gt_i64_e32 vcc, s[10:11], v[0:1]
	v_mov_b64_e32 v[4:5], v[0:1]
	v_mov_b32_e32 v2, v1
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_3
; %bb.2:
	v_lshlrev_b32_e32 v2, 2, v0
	global_load_dword v2, v2, s[8:9]
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v2, 0, v2
.LBB0_3:
	s_or_b64 exec, exec, s[0:1]
	s_sub_u32 s12, s2, s10
	s_subb_u32 s13, s3, s11
	s_load_dwordx2 s[4:5], s[4:5], 0x8
	s_ashr_i64 s[16:17], s[12:13], 2
	s_add_u32 s20, s16, 0xfffff400
	s_addc_u32 s21, s17, -1
	s_mov_b32 s0, 0
	v_cmp_gt_i64_e32 vcc, s[20:21], v[0:1]
	s_mov_b32 s1, s0
	v_mov_b32_e32 v3, v1
	v_mov_b64_e32 v[6:7], s[0:1]
	s_and_saveexec_b64 s[22:23], vcc
	s_cbranch_execz .LBB0_7
; %bb.4:
	s_lshl_b64 s[0:1], s[10:11], 2
	s_add_u32 s0, s14, s0
	s_addc_u32 s1, s15, s1
	s_add_u32 s0, s0, s18
	v_lshlrev_b32_e32 v1, 4, v0
	s_addc_u32 s1, s1, s19
	v_mov_b32_e32 v3, s1
	v_add_co_u32_e32 v1, vcc, s0, v1
	v_addc_co_u32_e32 v3, vcc, 0, v3, vcc
	v_add_co_u32_e32 v8, vcc, 0xc008, v1
	v_mov_b32_e32 v6, 0
	v_addc_co_u32_e32 v9, vcc, 0, v3, vcc
	s_mov_b64 s[24:25], 0
	s_movk_i32 s26, 0x1000
	v_mov_b32_e32 v7, v6
	v_mov_b32_e32 v3, v6
.LBB0_5:                                ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v18, vcc, 0xffff4000, v8
	v_addc_co_u32_e32 v19, vcc, -1, v9, vcc
	v_add_co_u32_e32 v20, vcc, 0xffff8000, v8
	v_addc_co_u32_e32 v21, vcc, -1, v9, vcc
	v_add_co_u32_e32 v26, vcc, 0xffffc000, v8
	global_load_dwordx4 v[10:13], v[18:19], off offset:-8
	global_load_dwordx4 v[14:17], v[20:21], off offset:-8
	v_addc_co_u32_e32 v27, vcc, -1, v9, vcc
	global_load_dwordx4 v[18:21], v[26:27], off offset:-8
	global_load_dwordx4 v[22:25], v[8:9], off offset:-8
	v_add_co_u32_e32 v4, vcc, s26, v4
	v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
	v_cmp_le_i64_e64 s[0:1], s[20:21], v[4:5]
	v_add_co_u32_e32 v8, vcc, 0x10000, v8
	v_addc_co_u32_e32 v9, vcc, 0, v9, vcc
	s_or_b64 s[24:25], s[0:1], s[24:25]
	s_waitcnt vmcnt(3)
	v_pk_add_f32 v[1:2], v[2:3], v[10:11]
	v_pk_add_f32 v[6:7], v[6:7], v[12:13]
	s_waitcnt vmcnt(2)
	v_pk_add_f32 v[1:2], v[1:2], v[14:15]
	v_pk_add_f32 v[6:7], v[6:7], v[16:17]
	s_waitcnt vmcnt(1)
	v_pk_add_f32 v[1:2], v[1:2], v[18:19]
	v_pk_add_f32 v[6:7], v[6:7], v[20:21]
	s_waitcnt vmcnt(0)
	v_pk_add_f32 v[2:3], v[1:2], v[22:23]
	v_pk_add_f32 v[6:7], v[6:7], v[24:25]
	s_andn2_b64 exec, exec, s[24:25]
	s_cbranch_execnz .LBB0_5
; %bb.6:
	s_or_b64 exec, exec, s[24:25]
.LBB0_7:
	s_or_b64 exec, exec, s[22:23]
	v_cmp_gt_i64_e32 vcc, s[16:17], v[4:5]
	s_and_saveexec_b64 s[20:21], vcc
	s_cbranch_execz .LBB0_11
; %bb.8:
	s_lshl_b64 s[0:1], s[10:11], 2
	s_add_u32 s0, s14, s0
	s_addc_u32 s1, s15, s1
	v_lshlrev_b64 v[8:9], 4, v[4:5]
	s_add_u32 s0, s0, s18
	s_addc_u32 s1, s1, s19
	v_mov_b32_e32 v1, s1
	v_add_co_u32_e32 v8, vcc, s0, v8
	v_addc_co_u32_e32 v1, vcc, v1, v9, vcc
	v_add_co_u32_e32 v8, vcc, 8, v8
	v_addc_co_u32_e32 v9, vcc, 0, v1, vcc
	s_mov_b64 s[14:15], 0
.LBB0_9:                                ; =>This Inner Loop Header: Depth=1
	global_load_dwordx4 v[10:13], v[8:9], off offset:-8
	v_add_co_u32_e32 v4, vcc, 0x400, v4
	v_addc_co_u32_e32 v5, vcc, 0, v5, vcc
	v_cmp_le_i64_e64 s[0:1], s[16:17], v[4:5]
	v_add_co_u32_e32 v8, vcc, 0x4000, v8
	v_addc_co_u32_e32 v9, vcc, 0, v9, vcc
	s_or_b64 s[14:15], s[0:1], s[14:15]
	s_waitcnt vmcnt(0)
	v_pk_add_f32 v[2:3], v[2:3], v[10:11]
	v_pk_add_f32 v[6:7], v[6:7], v[12:13]
	s_andn2_b64 exec, exec, s[14:15]
	s_cbranch_execnz .LBB0_9
; %bb.10:
	s_or_b64 exec, exec, s[14:15]
.LBB0_11:
	s_or_b64 exec, exec, s[20:21]
	s_and_b32 s0, s12, -4
	s_add_u32 s0, s0, s10
	s_addc_u32 s1, s13, s11
	v_mov_b32_e32 v1, s1
	v_add_co_u32_e32 v4, vcc, s0, v0
	v_addc_co_u32_e32 v5, vcc, 0, v1, vcc
	v_cmp_gt_i64_e32 vcc, s[2:3], v[4:5]
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_13
; %bb.12:
	v_lshlrev_b64 v[4:5], 2, v[4:5]
	v_mov_b32_e32 v1, s9
	v_add_co_u32_e32 v4, vcc, s8, v4
	v_addc_co_u32_e32 v5, vcc, v1, v5, vcc
	global_load_dword v1, v[4:5], off
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v2, v2, v1
.LBB0_13:
	s_or_b64 exec, exec, s[0:1]
	v_add_f32_e32 v1, v3, v2
	v_add_f32_e32 v2, v7, v6
	v_add_f32_e32 v2, v2, v1
	v_mbcnt_lo_u32_b32 v1, -1, 0
	v_mbcnt_hi_u32_b32 v6, -1, v1
	v_and_b32_e32 v7, 63, v6
	v_and_b32_e32 v3, 64, v6
	v_xor_b32_e32 v1, 32, v7
	v_add_u32_e32 v9, 64, v3
	v_cmp_lt_i32_e32 vcc, v1, v9
	v_cndmask_b32_e32 v1, v6, v1, vcc
	v_lshlrev_b32_e32 v1, 2, v1
	ds_bpermute_b32 v3, v1, v2
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v3, v2, v3
	v_xor_b32_e32 v2, 16, v7
	v_cmp_lt_i32_e32 vcc, v2, v9
	v_cndmask_b32_e32 v2, v6, v2, vcc
	v_lshlrev_b32_e32 v2, 2, v2
	ds_bpermute_b32 v4, v2, v3
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v4, v3, v4
	v_xor_b32_e32 v3, 8, v7
	v_cmp_lt_i32_e32 vcc, v3, v9
	v_cndmask_b32_e32 v3, v6, v3, vcc
	v_lshlrev_b32_e32 v3, 2, v3
	ds_bpermute_b32 v5, v3, v4
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v5, v4, v5
	v_xor_b32_e32 v4, 4, v7
	v_cmp_lt_i32_e32 vcc, v4, v9
	v_cndmask_b32_e32 v4, v6, v4, vcc
	v_lshlrev_b32_e32 v4, 2, v4
	ds_bpermute_b32 v8, v4, v5
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v8, v5, v8
	v_xor_b32_e32 v5, 2, v7
	v_cmp_lt_i32_e32 vcc, v5, v9
	v_cndmask_b32_e32 v5, v6, v5, vcc
	v_lshlrev_b32_e32 v5, 2, v5
	ds_bpermute_b32 v10, v5, v8
	v_xor_b32_e32 v7, 1, v7
	v_cmp_lt_i32_e32 vcc, v7, v9
	v_cndmask_b32_e32 v6, v6, v7, vcc
	v_lshlrev_b32_e32 v6, 2, v6
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v8, v8, v10
	ds_bpermute_b32 v9, v6, v8
	v_and_b32_e32 v7, 63, v0
	v_cmp_eq_u32_e32 vcc, 0, v7
	s_and_saveexec_b64 s[0:1], vcc
	s_cbranch_execz .LBB0_15
; %bb.14:
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v8, v8, v9
	v_lshrrev_b32_e32 v9, 4, v0
	v_and_b32_e32 v9, 60, v9
	ds_write_b32 v9, v8
.LBB0_15:
	s_or_b64 exec, exec, s[0:1]
	v_cmp_gt_u32_e64 s[0:1], 64, v0
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
	s_and_saveexec_b64 s[2:3], s[0:1]
	s_cbranch_execz .LBB0_20
; %bb.16:
	v_cmp_gt_u32_e64 s[0:1], 16, v7
	v_mov_b32_e32 v0, 0
	s_and_saveexec_b64 s[2:3], s[0:1]
	s_cbranch_execz .LBB0_18
; %bb.17:
	v_lshlrev_b32_e32 v0, 2, v7
	ds_read_b32 v0, v0
.LBB0_18:
	s_or_b64 exec, exec, s[2:3]
	s_waitcnt lgkmcnt(0)
	ds_bpermute_b32 v1, v1, v0
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v0, v0, v1
	ds_bpermute_b32 v1, v2, v0
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v0, v0, v1
	ds_bpermute_b32 v1, v3, v0
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v0, v0, v1
	ds_bpermute_b32 v1, v4, v0
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v0, v0, v1
	ds_bpermute_b32 v1, v5, v0
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v0, v0, v1
	ds_bpermute_b32 v1, v6, v0
	s_and_b64 exec, exec, vcc
	s_cbranch_execz .LBB0_20
; %bb.19:
	s_lshl_b64 s[0:1], s[6:7], 2
	s_add_u32 s0, s4, s0
	s_waitcnt lgkmcnt(0)
	v_add_f32_e32 v0, v0, v1
	s_addc_u32 s1, s5, s1
	v_mov_b32_e32 v1, 0
	global_store_dword v1, v0, s[0:1]
.LBB0_20:
	s_endpgm
	.section	.rodata,#alloc
	.p2align	6, 0x0
	.amdhsa_kernel _Z26hip_reduce_sum_fp32_kernelILi1024ELi4ELb1EEvPKfPfll
		.amdhsa_group_segment_fixed_size 64
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 32
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 28
		.amdhsa_next_free_sgpr 27
		.amdhsa_reserve_flat_scratch 0
		.amdhsa_reserve_xnack_mask 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z26hip_reduce_sum_fp32_kernelILi1024ELi4ELb1EEvPKfPfll,#alloc,#execinstr
.Lfunc_end0:
	.size	_Z26hip_reduce_sum_fp32_kernelILi1024ELi4ELb1EEvPKfPfll, .Lfunc_end0-_Z26hip_reduce_sum_fp32_kernelILi1024ELi4ELb1EEvPKfPfll
                                        ; -- End function
	.section	.AMDGPU.csdata
; Kernel info:
; codeLenInByte = 1220
; NumSgprs: 31
; NumVgprs: 28
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 64 bytes/workgroup (compile time only)
; SGPRBlocks: 3
; VGPRBlocks: 6
; NumSGPRsForWavesPerEU: 31
; NumVGPRsForWavesPerEU: 28
; Occupancy: 8
; WaveLimiterHint : 1
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.ident	"clang version 17.0.0"
	.section	".note.GNU-stack"
	.addrsig
	.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  write_only
        .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .offset:         16
        .size:           8
        .value_kind:     by_value
      - .offset:         24
        .size:           8
        .value_kind:     by_value
    .fp64_status:    0
    .group_segment_fixed_size: 64
    .kernarg_segment_align: 8
    .kernarg_segment_size: 32
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           _Z26hip_reduce_sum_fp32_kernelILi1024ELi4ELb1EEvPKfPfll
    .private_segment_fixed_size: 0
    .sgpr_count:     31
    .sgpr_spill_count: 0
    .symbol:         _Z26hip_reduce_sum_fp32_kernelILi1024ELi4ELb1EEvPKfPfll.kd
    .vgpr_count:     28
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   'amdgcn-amd-amdhsa--gfx936:sramecc+'
amdhsa.version:
  - 1
  - 1
...

	.end_amdgpu_metadata
