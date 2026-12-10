	.text
	.amdgcn_target "amdgcn-amd-amdhsa--gfx936:sramecc+"
	.section	.text._Z11fp32_chainsILi1EEvPfiff,#alloc,#execinstr
	.protected	_Z11fp32_chainsILi1EEvPfiff ; -- Begin function _Z11fp32_chainsILi1EEvPfiff
	.globl	_Z11fp32_chainsILi1EEvPfiff
	.p2align	8
	.type	_Z11fp32_chainsILi1EEvPfiff,@function
_Z11fp32_chainsILi1EEvPfiff:            ; @_Z11fp32_chainsILi1EEvPfiff
; %bb.0:                                ; %.critedge
	s_load_dword s9, s[4:5], 0x4
	s_load_dwordx4 s[0:3], s[6:7], 0x8
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s9, 0xffff
	s_mul_i32 s8, s8, s3
	v_add_u32_e32 v0, s8, v0
	v_and_b32_e32 v1, 15, v0
	s_cmp_lt_i32 s0, 1
	v_cvt_f32_ubyte0_e32 v2, v1
	s_cbranch_scc1 .LBB0_7
; %bb.1:                                ; %.preheader31.preheader
	s_add_i32 s3, s0, -1
	s_lshr_b32 s3, s3, 3
	s_add_i32 s3, s3, 1
	s_cmp_lt_u32 s0, 57
	s_cbranch_scc1 .LBB0_4
; %bb.2:                                ; %.preheader31.preheader.new
	s_and_b32 s0, s3, 0x3ffffff8
.LBB0_3:                                ; %.preheader31
                                        ; =>This Inner Loop Header: Depth=1
	v_mov_b32_e32 v1, s2
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	s_add_i32 s0, s0, -8
	s_cmp_lg_u32 s0, 0
	v_fma_f32 v2, s1, v2, v1
	s_cbranch_scc1 .LBB0_3
.LBB0_4:                                ; %.preheader.loopexit.unr-lcssa
	s_and_b32 s0, s3, 7
	s_cmp_eq_u32 s0, 0
	s_cbranch_scc1 .LBB0_6
.LBB0_5:                                ; %.preheader31.epil
                                        ; =>This Inner Loop Header: Depth=1
	v_mov_b32_e32 v1, s2
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	v_fma_f32 v2, s1, v2, v1
	s_add_i32 s0, s0, -1
	s_cmp_lg_u32 s0, 0
	v_fma_f32 v2, s1, v2, v1
	s_cbranch_scc1 .LBB0_5
.LBB0_6:                                ; %.preheader.loopexit
	v_add_f32_e32 v2, 0, v2
.LBB0_7:                                ; %.preheader
	s_load_dwordx2 s[0:1], s[6:7], 0x0
	v_mov_b32_e32 v1, 0
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v3, s1
	v_add_co_u32_e32 v0, vcc, s0, v0
	v_addc_co_u32_e32 v1, vcc, v3, v1, vcc
	global_store_dword v[0:1], v2, off
	s_endpgm
	.section	.rodata,#alloc
	.p2align	6, 0x0
	.amdhsa_kernel _Z11fp32_chainsILi1EEvPfiff
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 20
		.amdhsa_user_sgpr_count 8
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 1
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
		.amdhsa_next_free_vgpr 4
		.amdhsa_next_free_sgpr 10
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
	.section	.text._Z11fp32_chainsILi1EEvPfiff,#alloc,#execinstr
.Lfunc_end0:
	.size	_Z11fp32_chainsILi1EEvPfiff, .Lfunc_end0-_Z11fp32_chainsILi1EEvPfiff
                                        ; -- End function
	.section	.AMDGPU.csdata
; Kernel info:
; codeLenInByte = 1040
; NumSgprs: 14
; NumVgprs: 4
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 1
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 14
; NumVGPRsForWavesPerEU: 4
; Occupancy: 10
; WaveLimiterHint : 1
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 8
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._Z11fp32_chainsILi4EEvPfiff,#alloc,#execinstr
	.protected	_Z11fp32_chainsILi4EEvPfiff ; -- Begin function _Z11fp32_chainsILi4EEvPfiff
	.globl	_Z11fp32_chainsILi4EEvPfiff
	.p2align	8
	.type	_Z11fp32_chainsILi4EEvPfiff,@function
_Z11fp32_chainsILi4EEvPfiff:            ; @_Z11fp32_chainsILi4EEvPfiff
; %bb.0:                                ; %.preheader34
	s_load_dword s9, s[4:5], 0x4
	s_load_dwordx4 s[0:3], s[6:7], 0x8
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s9, 0xffff
	s_mul_i32 s8, s8, s3
	v_add_u32_e32 v0, s8, v0
	v_and_b32_e32 v3, 15, v0
	v_add_u32_e32 v2, 1, v3
	v_cvt_f32_ubyte0_e32 v1, v3
	v_add_u32_e32 v4, 3, v3
	v_add_u32_e32 v3, 2, v3
	v_cvt_f32_ubyte0_e32 v2, v2
	v_cvt_f32_ubyte0_e32 v3, v3
	s_cmp_lt_i32 s0, 1
	v_cvt_f32_ubyte0_e32 v4, v4
	s_cbranch_scc1 .LBB1_6
; %bb.1:                                ; %.preheader33.preheader
	s_add_i32 s3, s0, -1
	s_lshr_b32 s4, s3, 3
	s_add_i32 s4, s4, 1
	s_cmp_lt_u32 s0, 9
	s_cbranch_scc1 .LBB1_4
; %bb.2:                                ; %.preheader33.preheader.new
	s_and_b32 s5, s4, 0x3ffffffe
	s_mov_b32 s0, s1
	s_mov_b32 s3, s2
.LBB1_3:                                ; %.preheader33
                                        ; =>This Inner Loop Header: Depth=1
	v_mov_b64_e32 v[5:6], s[0:1]
	v_mov_b64_e32 v[7:8], s[2:3]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	s_add_i32 s5, s5, -2
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	s_cmp_lg_u32 s5, 0
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	s_cbranch_scc1 .LBB1_3
.LBB1_4:                                ; %.preheader.loopexit.unr-lcssa
	s_bitcmp0_b32 s4, 0
	s_cbranch_scc1 .LBB1_6
; %bb.5:                                ; %.preheader33.epil
	s_mov_b32 s0, s1
	s_mov_b32 s3, s2
	v_mov_b64_e32 v[5:6], s[0:1]
	v_mov_b64_e32 v[7:8], s[2:3]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
	v_pk_fma_f32 v[1:2], v[1:2], v[5:6], v[7:8]
	v_pk_fma_f32 v[3:4], v[3:4], v[5:6], v[7:8]
.LBB1_6:                                ; %.preheader
	v_add_f32_e32 v1, 0, v1
	s_load_dwordx2 s[0:1], s[6:7], 0x0
	v_add_f32_e32 v1, v1, v2
	v_add_f32_e32 v1, v1, v3
	v_add_f32_e32 v2, v1, v4
	v_mov_b32_e32 v1, 0
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v3, s1
	v_add_co_u32_e32 v0, vcc, s0, v0
	v_addc_co_u32_e32 v1, vcc, v3, v1, vcc
	global_store_dword v[0:1], v2, off
	s_endpgm
	.section	.rodata,#alloc
	.p2align	6, 0x0
	.amdhsa_kernel _Z11fp32_chainsILi4EEvPfiff
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 20
		.amdhsa_user_sgpr_count 8
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 1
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
		.amdhsa_next_free_vgpr 9
		.amdhsa_next_free_sgpr 10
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
	.section	.text._Z11fp32_chainsILi4EEvPfiff,#alloc,#execinstr
.Lfunc_end1:
	.size	_Z11fp32_chainsILi4EEvPfiff, .Lfunc_end1-_Z11fp32_chainsILi4EEvPfiff
                                        ; -- End function
	.section	.AMDGPU.csdata
; Kernel info:
; codeLenInByte = 796
; NumSgprs: 14
; NumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 1
; VGPRBlocks: 2
; NumSGPRsForWavesPerEU: 14
; NumVGPRsForWavesPerEU: 9
; Occupancy: 10
; WaveLimiterHint : 1
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 8
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._Z11fp32_chainsILi8EEvPfiff,#alloc,#execinstr
	.protected	_Z11fp32_chainsILi8EEvPfiff ; -- Begin function _Z11fp32_chainsILi8EEvPfiff
	.globl	_Z11fp32_chainsILi8EEvPfiff
	.p2align	8
	.type	_Z11fp32_chainsILi8EEvPfiff,@function
_Z11fp32_chainsILi8EEvPfiff:            ; @_Z11fp32_chainsILi8EEvPfiff
; %bb.0:                                ; %.preheader34
	s_load_dword s9, s[4:5], 0x4
	s_load_dwordx4 s[0:3], s[6:7], 0x8
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s9, 0xffff
	s_mul_i32 s8, s8, s3
	v_add_u32_e32 v0, s8, v0
	v_and_b32_e32 v7, 15, v0
	v_add_u32_e32 v2, 1, v7
	v_cvt_f32_ubyte0_e32 v1, v7
	v_add_u32_e32 v4, 3, v7
	v_add_u32_e32 v3, 2, v7
	v_add_u32_e32 v6, 5, v7
	v_add_u32_e32 v5, 4, v7
	v_add_u32_e32 v8, 7, v7
	v_add_u32_e32 v7, 6, v7
	v_cvt_f32_ubyte0_e32 v2, v2
	v_cvt_f32_ubyte0_e32 v3, v3
	v_cvt_f32_ubyte0_e32 v4, v4
	v_cvt_f32_ubyte0_e32 v5, v5
	v_cvt_f32_ubyte0_e32 v6, v6
	v_cvt_f32_ubyte0_e32 v7, v7
	s_cmp_lt_i32 s0, 1
	v_cvt_f32_ubyte0_e32 v8, v8
	s_cbranch_scc1 .LBB2_3
; %bb.1:                                ; %.preheader33.preheader
	s_mov_b32 s4, s1
	s_mov_b32 s5, s1
	s_mov_b32 s3, s2
	s_mov_b32 s1, 0
.LBB2_2:                                ; %.preheader33
                                        ; =>This Inner Loop Header: Depth=1
	v_mov_b64_e32 v[9:10], s[4:5]
	v_mov_b64_e32 v[11:12], s[2:3]
	v_pk_fma_f32 v[1:2], v[1:2], v[9:10], v[11:12]
	v_pk_fma_f32 v[3:4], v[3:4], v[9:10], v[11:12]
	v_pk_fma_f32 v[5:6], v[5:6], v[9:10], v[11:12]
	v_pk_fma_f32 v[7:8], v[7:8], v[9:10], v[11:12]
	v_pk_fma_f32 v[1:2], v[1:2], v[9:10], v[11:12]
	v_pk_fma_f32 v[3:4], v[3:4], v[9:10], v[11:12]
	v_pk_fma_f32 v[5:6], v[5:6], v[9:10], v[11:12]
	v_pk_fma_f32 v[7:8], v[7:8], v[9:10], v[11:12]
	v_pk_fma_f32 v[1:2], v[1:2], v[9:10], v[11:12]
	v_pk_fma_f32 v[3:4], v[3:4], v[9:10], v[11:12]
	v_pk_fma_f32 v[5:6], v[5:6], v[9:10], v[11:12]
	v_pk_fma_f32 v[7:8], v[7:8], v[9:10], v[11:12]
	v_pk_fma_f32 v[1:2], v[1:2], v[9:10], v[11:12]
	v_pk_fma_f32 v[3:4], v[3:4], v[9:10], v[11:12]
	v_pk_fma_f32 v[5:6], v[5:6], v[9:10], v[11:12]
	v_pk_fma_f32 v[7:8], v[7:8], v[9:10], v[11:12]
	v_pk_fma_f32 v[1:2], v[1:2], v[9:10], v[11:12]
	v_pk_fma_f32 v[3:4], v[3:4], v[9:10], v[11:12]
	v_pk_fma_f32 v[5:6], v[5:6], v[9:10], v[11:12]
	v_pk_fma_f32 v[7:8], v[7:8], v[9:10], v[11:12]
	v_pk_fma_f32 v[1:2], v[1:2], v[9:10], v[11:12]
	v_pk_fma_f32 v[3:4], v[3:4], v[9:10], v[11:12]
	v_pk_fma_f32 v[5:6], v[5:6], v[9:10], v[11:12]
	v_pk_fma_f32 v[7:8], v[7:8], v[9:10], v[11:12]
	v_pk_fma_f32 v[1:2], v[1:2], v[9:10], v[11:12]
	v_pk_fma_f32 v[3:4], v[3:4], v[9:10], v[11:12]
	v_pk_fma_f32 v[5:6], v[5:6], v[9:10], v[11:12]
	v_pk_fma_f32 v[7:8], v[7:8], v[9:10], v[11:12]
	s_add_i32 s1, s1, 8
	v_pk_fma_f32 v[1:2], v[1:2], v[9:10], v[11:12]
	v_pk_fma_f32 v[3:4], v[3:4], v[9:10], v[11:12]
	v_pk_fma_f32 v[5:6], v[5:6], v[9:10], v[11:12]
	s_cmp_lt_i32 s1, s0
	v_pk_fma_f32 v[7:8], v[7:8], v[9:10], v[11:12]
	s_cbranch_scc1 .LBB2_2
.LBB2_3:                                ; %.preheader
	v_add_f32_e32 v1, 0, v1
	v_add_f32_e32 v1, v1, v2
	v_add_f32_e32 v1, v1, v3
	v_add_f32_e32 v1, v1, v4
	v_add_f32_e32 v1, v1, v5
	s_load_dwordx2 s[0:1], s[6:7], 0x0
	v_add_f32_e32 v1, v1, v6
	v_add_f32_e32 v1, v1, v7
	v_add_f32_e32 v2, v1, v8
	v_mov_b32_e32 v1, 0
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v3, s1
	v_add_co_u32_e32 v0, vcc, s0, v0
	v_addc_co_u32_e32 v1, vcc, v3, v1, vcc
	global_store_dword v[0:1], v2, off
	s_endpgm
	.section	.rodata,#alloc
	.p2align	6, 0x0
	.amdhsa_kernel _Z11fp32_chainsILi8EEvPfiff
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 20
		.amdhsa_user_sgpr_count 8
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 1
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
		.amdhsa_next_free_vgpr 13
		.amdhsa_next_free_sgpr 10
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
	.section	.text._Z11fp32_chainsILi8EEvPfiff,#alloc,#execinstr
.Lfunc_end2:
	.size	_Z11fp32_chainsILi8EEvPfiff, .Lfunc_end2-_Z11fp32_chainsILi8EEvPfiff
                                        ; -- End function
	.section	.AMDGPU.csdata
; Kernel info:
; codeLenInByte = 608
; NumSgprs: 14
; NumVgprs: 13
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 1
; VGPRBlocks: 3
; NumSGPRsForWavesPerEU: 14
; NumVGPRsForWavesPerEU: 13
; Occupancy: 10
; WaveLimiterHint : 1
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 8
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.section	.text._Z11fp32_chainsILi16EEvPfiff,#alloc,#execinstr
	.protected	_Z11fp32_chainsILi16EEvPfiff ; -- Begin function _Z11fp32_chainsILi16EEvPfiff
	.globl	_Z11fp32_chainsILi16EEvPfiff
	.p2align	8
	.type	_Z11fp32_chainsILi16EEvPfiff,@function
_Z11fp32_chainsILi16EEvPfiff:           ; @_Z11fp32_chainsILi16EEvPfiff
; %bb.0:                                ; %.preheader34
	s_load_dword s9, s[4:5], 0x4
	s_load_dwordx4 s[0:3], s[6:7], 0x8
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s9, 0xffff
	s_mul_i32 s8, s8, s3
	v_add_u32_e32 v0, s8, v0
	v_and_b32_e32 v15, 15, v0
	v_add_u32_e32 v2, 1, v15
	v_cvt_f32_ubyte0_e32 v1, v15
	v_add_u32_e32 v4, 3, v15
	v_add_u32_e32 v3, 2, v15
	v_add_u32_e32 v6, 5, v15
	v_add_u32_e32 v5, 4, v15
	v_add_u32_e32 v8, 7, v15
	v_add_u32_e32 v7, 6, v15
	v_add_u32_e32 v10, 9, v15
	v_add_u32_e32 v9, 8, v15
	v_add_u32_e32 v12, 11, v15
	v_add_u32_e32 v11, 10, v15
	v_add_u32_e32 v14, 13, v15
	v_add_u32_e32 v13, 12, v15
	v_add_u32_e32 v16, 15, v15
	v_add_u32_e32 v15, 14, v15
	v_cvt_f32_ubyte0_e32 v2, v2
	v_cvt_f32_ubyte0_e32 v3, v3
	v_cvt_f32_ubyte0_e32 v4, v4
	v_cvt_f32_ubyte0_e32 v5, v5
	v_cvt_f32_ubyte0_e32 v6, v6
	v_cvt_f32_ubyte0_e32 v7, v7
	v_cvt_f32_ubyte0_e32 v8, v8
	v_cvt_f32_ubyte0_e32 v9, v9
	v_cvt_f32_ubyte0_e32 v10, v10
	v_cvt_f32_ubyte0_e32 v11, v11
	v_cvt_f32_ubyte0_e32 v12, v12
	v_cvt_f32_ubyte0_e32 v13, v13
	v_cvt_f32_ubyte0_e32 v14, v14
	v_cvt_f32_ubyte0_e32 v15, v15
	s_cmp_lt_i32 s0, 1
	v_cvt_f32_ubyte0_e32 v16, v16
	s_cbranch_scc1 .LBB3_3
; %bb.1:                                ; %.preheader33.preheader
	s_mov_b32 s4, s1
	s_mov_b32 s5, s1
	s_mov_b32 s3, s2
	s_mov_b32 s1, 0
.LBB3_2:                                ; %.preheader33
                                        ; =>This Inner Loop Header: Depth=1
	v_mov_b64_e32 v[17:18], s[4:5]
	v_mov_b64_e32 v[19:20], s[2:3]
	v_pk_fma_f32 v[1:2], v[1:2], v[17:18], v[19:20]
	v_pk_fma_f32 v[3:4], v[3:4], v[17:18], v[19:20]
	v_pk_fma_f32 v[5:6], v[5:6], v[17:18], v[19:20]
	v_pk_fma_f32 v[7:8], v[7:8], v[17:18], v[19:20]
	v_pk_fma_f32 v[9:10], v[9:10], v[17:18], v[19:20]
	v_pk_fma_f32 v[11:12], v[11:12], v[17:18], v[19:20]
	v_pk_fma_f32 v[13:14], v[13:14], v[17:18], v[19:20]
	v_pk_fma_f32 v[15:16], v[15:16], v[17:18], v[19:20]
	v_pk_fma_f32 v[1:2], v[1:2], v[17:18], v[19:20]
	v_pk_fma_f32 v[3:4], v[3:4], v[17:18], v[19:20]
	v_pk_fma_f32 v[5:6], v[5:6], v[17:18], v[19:20]
	v_pk_fma_f32 v[7:8], v[7:8], v[17:18], v[19:20]
	v_pk_fma_f32 v[9:10], v[9:10], v[17:18], v[19:20]
	v_pk_fma_f32 v[11:12], v[11:12], v[17:18], v[19:20]
	v_pk_fma_f32 v[13:14], v[13:14], v[17:18], v[19:20]
	v_pk_fma_f32 v[15:16], v[15:16], v[17:18], v[19:20]
	v_pk_fma_f32 v[1:2], v[1:2], v[17:18], v[19:20]
	v_pk_fma_f32 v[3:4], v[3:4], v[17:18], v[19:20]
	v_pk_fma_f32 v[5:6], v[5:6], v[17:18], v[19:20]
	v_pk_fma_f32 v[7:8], v[7:8], v[17:18], v[19:20]
	v_pk_fma_f32 v[9:10], v[9:10], v[17:18], v[19:20]
	v_pk_fma_f32 v[11:12], v[11:12], v[17:18], v[19:20]
	v_pk_fma_f32 v[13:14], v[13:14], v[17:18], v[19:20]
	v_pk_fma_f32 v[15:16], v[15:16], v[17:18], v[19:20]
	v_pk_fma_f32 v[1:2], v[1:2], v[17:18], v[19:20]
	v_pk_fma_f32 v[3:4], v[3:4], v[17:18], v[19:20]
	v_pk_fma_f32 v[5:6], v[5:6], v[17:18], v[19:20]
	v_pk_fma_f32 v[7:8], v[7:8], v[17:18], v[19:20]
	v_pk_fma_f32 v[9:10], v[9:10], v[17:18], v[19:20]
	v_pk_fma_f32 v[11:12], v[11:12], v[17:18], v[19:20]
	v_pk_fma_f32 v[13:14], v[13:14], v[17:18], v[19:20]
	v_pk_fma_f32 v[15:16], v[15:16], v[17:18], v[19:20]
	v_pk_fma_f32 v[1:2], v[1:2], v[17:18], v[19:20]
	v_pk_fma_f32 v[3:4], v[3:4], v[17:18], v[19:20]
	v_pk_fma_f32 v[5:6], v[5:6], v[17:18], v[19:20]
	v_pk_fma_f32 v[7:8], v[7:8], v[17:18], v[19:20]
	v_pk_fma_f32 v[9:10], v[9:10], v[17:18], v[19:20]
	v_pk_fma_f32 v[11:12], v[11:12], v[17:18], v[19:20]
	v_pk_fma_f32 v[13:14], v[13:14], v[17:18], v[19:20]
	v_pk_fma_f32 v[15:16], v[15:16], v[17:18], v[19:20]
	v_pk_fma_f32 v[1:2], v[1:2], v[17:18], v[19:20]
	v_pk_fma_f32 v[3:4], v[3:4], v[17:18], v[19:20]
	v_pk_fma_f32 v[5:6], v[5:6], v[17:18], v[19:20]
	v_pk_fma_f32 v[7:8], v[7:8], v[17:18], v[19:20]
	v_pk_fma_f32 v[9:10], v[9:10], v[17:18], v[19:20]
	v_pk_fma_f32 v[11:12], v[11:12], v[17:18], v[19:20]
	v_pk_fma_f32 v[13:14], v[13:14], v[17:18], v[19:20]
	v_pk_fma_f32 v[15:16], v[15:16], v[17:18], v[19:20]
	v_pk_fma_f32 v[1:2], v[1:2], v[17:18], v[19:20]
	v_pk_fma_f32 v[3:4], v[3:4], v[17:18], v[19:20]
	v_pk_fma_f32 v[5:6], v[5:6], v[17:18], v[19:20]
	v_pk_fma_f32 v[7:8], v[7:8], v[17:18], v[19:20]
	v_pk_fma_f32 v[9:10], v[9:10], v[17:18], v[19:20]
	v_pk_fma_f32 v[11:12], v[11:12], v[17:18], v[19:20]
	v_pk_fma_f32 v[13:14], v[13:14], v[17:18], v[19:20]
	v_pk_fma_f32 v[15:16], v[15:16], v[17:18], v[19:20]
	s_add_i32 s1, s1, 8
	v_pk_fma_f32 v[1:2], v[1:2], v[17:18], v[19:20]
	v_pk_fma_f32 v[3:4], v[3:4], v[17:18], v[19:20]
	v_pk_fma_f32 v[5:6], v[5:6], v[17:18], v[19:20]
	v_pk_fma_f32 v[7:8], v[7:8], v[17:18], v[19:20]
	v_pk_fma_f32 v[9:10], v[9:10], v[17:18], v[19:20]
	v_pk_fma_f32 v[11:12], v[11:12], v[17:18], v[19:20]
	v_pk_fma_f32 v[13:14], v[13:14], v[17:18], v[19:20]
	s_cmp_lt_i32 s1, s0
	v_pk_fma_f32 v[15:16], v[15:16], v[17:18], v[19:20]
	s_cbranch_scc1 .LBB3_2
.LBB3_3:                                ; %.preheader
	v_add_f32_e32 v1, 0, v1
	v_add_f32_e32 v1, v1, v2
	v_add_f32_e32 v1, v1, v3
	v_add_f32_e32 v1, v1, v4
	v_add_f32_e32 v1, v1, v5
	v_add_f32_e32 v1, v1, v6
	v_add_f32_e32 v1, v1, v7
	v_add_f32_e32 v1, v1, v8
	v_add_f32_e32 v1, v1, v9
	v_add_f32_e32 v1, v1, v10
	v_add_f32_e32 v1, v1, v11
	v_add_f32_e32 v1, v1, v12
	v_add_f32_e32 v1, v1, v13
	s_load_dwordx2 s[0:1], s[6:7], 0x0
	v_add_f32_e32 v1, v1, v14
	v_add_f32_e32 v1, v1, v15
	v_add_f32_e32 v2, v1, v16
	v_mov_b32_e32 v1, 0
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v3, s1
	v_add_co_u32_e32 v0, vcc, s0, v0
	v_addc_co_u32_e32 v1, vcc, v3, v1, vcc
	global_store_dword v[0:1], v2, off
	s_endpgm
	.section	.rodata,#alloc
	.p2align	6, 0x0
	.amdhsa_kernel _Z11fp32_chainsILi16EEvPfiff
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 20
		.amdhsa_user_sgpr_count 8
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 1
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
		.amdhsa_next_free_vgpr 21
		.amdhsa_next_free_sgpr 10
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
	.section	.text._Z11fp32_chainsILi16EEvPfiff,#alloc,#execinstr
.Lfunc_end3:
	.size	_Z11fp32_chainsILi16EEvPfiff, .Lfunc_end3-_Z11fp32_chainsILi16EEvPfiff
                                        ; -- End function
	.section	.AMDGPU.csdata
; Kernel info:
; codeLenInByte = 1088
; NumSgprs: 14
; NumVgprs: 21
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 1
; VGPRBlocks: 5
; NumSGPRsForWavesPerEU: 14
; NumVGPRsForWavesPerEU: 21
; Occupancy: 10
; WaveLimiterHint : 1
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 8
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
      - .offset:         8
        .size:           4
        .value_kind:     by_value
      - .offset:         12
        .size:           4
        .value_kind:     by_value
      - .offset:         16
        .size:           4
        .value_kind:     by_value
    .fp64_status:    0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 20
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z11fp32_chainsILi1EEvPfiff
    .private_segment_fixed_size: 0
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         _Z11fp32_chainsILi1EEvPfiff.kd
    .vgpr_count:     4
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .offset:         8
        .size:           4
        .value_kind:     by_value
      - .offset:         12
        .size:           4
        .value_kind:     by_value
      - .offset:         16
        .size:           4
        .value_kind:     by_value
    .fp64_status:    0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 20
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z11fp32_chainsILi4EEvPfiff
    .private_segment_fixed_size: 0
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         _Z11fp32_chainsILi4EEvPfiff.kd
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .offset:         8
        .size:           4
        .value_kind:     by_value
      - .offset:         12
        .size:           4
        .value_kind:     by_value
      - .offset:         16
        .size:           4
        .value_kind:     by_value
    .fp64_status:    0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 20
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z11fp32_chainsILi8EEvPfiff
    .private_segment_fixed_size: 0
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         _Z11fp32_chainsILi8EEvPfiff.kd
    .vgpr_count:     13
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .offset:         8
        .size:           4
        .value_kind:     by_value
      - .offset:         12
        .size:           4
        .value_kind:     by_value
      - .offset:         16
        .size:           4
        .value_kind:     by_value
    .fp64_status:    0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 20
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z11fp32_chainsILi16EEvPfiff
    .private_segment_fixed_size: 0
    .sgpr_count:     14
    .sgpr_spill_count: 0
    .symbol:         _Z11fp32_chainsILi16EEvPfiff.kd
    .vgpr_count:     21
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   'amdgcn-amd-amdhsa--gfx936:sramecc+'
amdhsa.version:
  - 1
  - 1
...

	.end_amdgpu_metadata
