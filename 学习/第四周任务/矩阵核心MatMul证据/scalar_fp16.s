	.text
	.amdgcn_target "amdgcn-amd-amdhsa--gfx936:sramecc+"
	.protected	_Z20mm_scalar_tiled_fp16PK6__halfS1_PS_iii ; -- Begin function _Z20mm_scalar_tiled_fp16PK6__halfS1_PS_iii
	.globl	_Z20mm_scalar_tiled_fp16PK6__halfS1_PS_iii
	.p2align	8
	.type	_Z20mm_scalar_tiled_fp16PK6__halfS1_PS_iii,@function
_Z20mm_scalar_tiled_fp16PK6__halfS1_PS_iii: ; @_Z20mm_scalar_tiled_fp16PK6__halfS1_PS_iii
; %bb.0:
	s_load_dwordx4 s[8:11], s[4:5], 0x18
	s_load_dwordx2 s[12:13], s[4:5], 0x10
	s_lshl_b32 s2, s6, 4
	v_lshl_add_u32 v5, s7, 4, v1
	v_add_u32_e32 v2, s2, v0
	s_waitcnt lgkmcnt(0)
	s_cmp_lt_i32 s9, 1
	v_cmp_gt_i32_e32 vcc, s8, v5
	v_cmp_gt_i32_e64 s[0:1], s10, v2
	s_cbranch_scc1 .LBB0_8
; %bb.1:
	s_load_dwordx4 s[4:7], s[4:5], 0x0
	v_mul_lo_u32 v4, v1, s10
	v_mul_lo_u32 v6, v5, s9
	v_lshlrev_b32_e32 v3, 2, v0
	v_lshlrev_b32_e32 v7, 6, v1
	v_or_b32_e32 v9, 0x400, v3
	v_add_u32_e32 v8, v7, v3
	v_add_u32_e32 v10, v9, v7
	v_add3_u32 v3, v0, v4, s2
	s_lshl_b32 s11, s10, 4
	s_mov_b32 s16, 0
	v_mov_b32_e32 v11, 0
	s_branch .LBB0_3
.LBB0_2:                                ;   in Loop: Header=BB0_3 Depth=1
	s_or_b64 exec, exec, s[14:15]
	ds_write_b32 v10, v4
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
	ds_read2_b32 v[20:21], v9 offset1:16
	ds_read_b128 v[12:15], v7
	ds_read2_b32 v[22:23], v9 offset0:32 offset1:48
	ds_read_b128 v[16:19], v7 offset:16
	ds_read2_b32 v[24:25], v9 offset0:64 offset1:80
	s_add_i32 s16, s16, 16
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v11, v12, v20
	v_fmac_f32_e32 v11, v13, v21
	ds_read2_b32 v[20:21], v9 offset0:96 offset1:112
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v11, v14, v22
	v_fmac_f32_e32 v11, v15, v23
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v11, v16, v24
	v_fmac_f32_e32 v11, v17, v25
	ds_read2_b32 v[22:23], v9 offset0:128 offset1:144
	ds_read_b128 v[12:15], v7 offset:32
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v11, v18, v20
	v_fmac_f32_e32 v11, v19, v21
	ds_read_b128 v[16:19], v7 offset:48
	ds_read2_b32 v[20:21], v9 offset0:160 offset1:176
	ds_read2_b32 v[24:25], v9 offset0:192 offset1:208
	s_waitcnt lgkmcnt(3)
	v_fmac_f32_e32 v11, v12, v22
	v_fmac_f32_e32 v11, v13, v23
	ds_read2_b32 v[12:13], v9 offset0:224 offset1:240
	s_waitcnt lgkmcnt(2)
	v_fmac_f32_e32 v11, v14, v20
	v_fmac_f32_e32 v11, v15, v21
	s_waitcnt lgkmcnt(1)
	v_fmac_f32_e32 v11, v16, v24
	v_fmac_f32_e32 v11, v17, v25
	s_waitcnt lgkmcnt(0)
	v_fmac_f32_e32 v11, v18, v12
	v_fmac_f32_e32 v11, v19, v13
	s_cmp_ge_i32 s16, s9
	v_add_u32_e32 v3, s11, v3
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
	s_cbranch_scc1 .LBB0_7
.LBB0_3:                                ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v4, s16, v0
	v_cmp_gt_i32_e64 s[2:3], s9, v4
	s_and_b64 s[2:3], vcc, s[2:3]
	v_mov_b32_e32 v4, 0
	s_and_saveexec_b64 s[14:15], s[2:3]
	s_cbranch_execz .LBB0_5
; %bb.4:                                ;   in Loop: Header=BB0_3 Depth=1
	v_add3_u32 v12, s16, v0, v6
	v_ashrrev_i32_e32 v13, 31, v12
	v_lshlrev_b64 v[12:13], 1, v[12:13]
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v4, s5
	v_add_co_u32_e64 v12, s[2:3], s4, v12
	v_addc_co_u32_e64 v13, s[2:3], v4, v13, s[2:3]
	global_load_ushort v4, v[12:13], off
	s_waitcnt vmcnt(0)
	v_cvt_f32_f16_e32 v4, v4
.LBB0_5:                                ;   in Loop: Header=BB0_3 Depth=1
	s_or_b64 exec, exec, s[14:15]
	v_add_u32_e32 v12, s16, v1
	v_cmp_gt_i32_e64 s[2:3], s9, v12
	ds_write_b32 v8, v4
	s_and_b64 s[2:3], s[2:3], s[0:1]
	v_mov_b32_e32 v4, 0
	s_and_saveexec_b64 s[14:15], s[2:3]
	s_cbranch_execz .LBB0_2
; %bb.6:                                ;   in Loop: Header=BB0_3 Depth=1
	v_ashrrev_i32_e32 v4, 31, v3
	v_lshlrev_b64 v[12:13], 1, v[3:4]
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v4, s7
	v_add_co_u32_e64 v12, s[2:3], s6, v12
	v_addc_co_u32_e64 v13, s[2:3], v4, v13, s[2:3]
	global_load_ushort v4, v[12:13], off
	s_waitcnt vmcnt(0)
	v_cvt_f32_f16_e32 v4, v4
	s_branch .LBB0_2
.LBB0_7:
	v_cvt_f16_f32_e32 v0, v11
	s_branch .LBB0_9
.LBB0_8:
	v_mov_b32_e32 v0, 0
.LBB0_9:
	v_cmp_gt_i32_e32 vcc, s8, v5
	v_cmp_gt_i32_e64 s[0:1], s10, v2
	s_and_b64 s[0:1], vcc, s[0:1]
	s_and_saveexec_b64 s[2:3], s[0:1]
	s_cbranch_execz .LBB0_11
; %bb.10:
	v_mad_u64_u32 v[1:2], s[0:1], v5, s10, v[2:3]
	v_mov_b32_e32 v3, s13
	v_ashrrev_i32_e32 v2, 31, v1
	v_lshlrev_b64 v[1:2], 1, v[1:2]
	v_add_co_u32_e32 v1, vcc, s12, v1
	v_addc_co_u32_e32 v2, vcc, v3, v2, vcc
	global_store_short v[1:2], v0, off
.LBB0_11:
	s_endpgm
	.section	.rodata,#alloc
	.p2align	6, 0x0
	.amdhsa_kernel _Z20mm_scalar_tiled_fp16PK6__halfS1_PS_iii
		.amdhsa_group_segment_fixed_size 2048
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 36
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
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 1
		.amdhsa_next_free_vgpr 26
		.amdhsa_next_free_sgpr 17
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
	.text
.Lfunc_end0:
	.size	_Z20mm_scalar_tiled_fp16PK6__halfS1_PS_iii, .Lfunc_end0-_Z20mm_scalar_tiled_fp16PK6__halfS1_PS_iii
                                        ; -- End function
	.section	.AMDGPU.csdata
; Kernel info:
; codeLenInByte = 656
; NumSgprs: 21
; NumVgprs: 26
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 2048 bytes/workgroup (compile time only)
; SGPRBlocks: 2
; VGPRBlocks: 6
; NumSGPRsForWavesPerEU: 21
; NumVGPRsForWavesPerEU: 26
; Occupancy: 9
; WaveLimiterHint : 1
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 1
	.ident	"clang version 17.0.0"
	.section	".note.GNU-stack"
	.addrsig
	.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .actual_access:  read_only
        .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  write_only
        .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     by_value
    .fp64_status:    0
    .group_segment_fixed_size: 2048
    .kernarg_segment_align: 8
    .kernarg_segment_size: 36
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z20mm_scalar_tiled_fp16PK6__halfS1_PS_iii
    .private_segment_fixed_size: 0
    .sgpr_count:     21
    .sgpr_spill_count: 0
    .symbol:         _Z20mm_scalar_tiled_fp16PK6__halfS1_PS_iii.kd
    .vgpr_count:     26
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   'amdgcn-amd-amdhsa--gfx936:sramecc+'
amdhsa.version:
  - 1
  - 1
...

	.end_amdgpu_metadata
