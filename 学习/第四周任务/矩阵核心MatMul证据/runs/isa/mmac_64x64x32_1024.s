	.text
	.amdgcn_target "amdgcn-amd-amdhsa--gfx936:sramecc+"
	.protected	gemm_kernel             ; -- Begin function gemm_kernel
	.globl	gemm_kernel
	.p2align	8
	.type	gemm_kernel,@function
gemm_kernel:                            ; @gemm_kernel
; %bb.0:
	v_lshlrev_b32_e32 v1, 7, v0
	v_lshlrev_b32_e32 v2, 2, v0
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	s_load_dwordx2 s[0:1], s[4:5], 0x10
	s_lshl_b32 s4, s7, 16
	v_and_b32_e32 v1, 0x3c00, v1
	v_and_b32_e32 v2, 28, v2
	v_or3_b32 v1, v1, s4, v2
	v_and_b32_e32 v2, 7, v0
	v_lshrrev_b32_e32 v3, 4, v0
	v_lshlrev_b32_e32 v34, 1, v1
	v_lshlrev_b32_e32 v1, 3, v0
	v_xor_b32_e32 v2, v2, v3
	v_and_b32_e32 v10, 0x3c0, v1
	v_and_b32_e32 v4, 15, v0
	v_lshlrev_b32_e32 v5, 4, v0
	v_lshl_or_b32 v2, v2, 3, v10
	v_and_b32_e32 v6, 0x400, v5
	v_lshlrev_b32_e32 v7, 5, v0
	s_movk_i32 s5, 0x1e0
	v_add_u32_e32 v35, 0, v2
	v_xor_b32_e32 v2, v3, v4
	v_and_b32_e32 v1, 0x380, v1
	v_and_or_b32 v6, v7, s5, v6
	v_lshl_or_b32 v2, v2, 3, v1
	s_add_i32 s5, 0, 0x1000
	v_add_u32_e32 v36, s5, v2
	v_or_b32_e32 v2, 8, v3
	v_xor_b32_e32 v2, v2, v4
	v_bfe_u32 v33, v0, 4, 2
	v_bfe_u32 v8, v0, 1, 3
	v_lshl_or_b32 v1, v2, 3, v1
	v_lshrrev_b32_e32 v7, 2, v0
	v_add_u32_e32 v37, s5, v1
	v_xor_b32_e32 v1, v33, v8
	v_lshlrev_b32_e32 v2, 1, v6
	v_and_b32_e32 v7, 12, v7
	v_lshl_or_b32 v1, v1, 3, v2
	v_or_b32_e32 v5, v5, v0
	v_bfe_u32 v9, v0, 2, 2
	v_add_u32_e32 v38, 0, v1
	v_or_b32_e32 v1, 1, v7
	v_or_b32_e32 v10, 2, v7
	v_or_b32_e32 v12, 3, v7
	v_and_b32_e32 v5, 0x303, v5
	v_xor_b32_e32 v6, v1, v9
	v_xor_b32_e32 v11, v10, v9
	v_xor_b32_e32 v13, v12, v9
	v_or_b32_e32 v14, 4, v9
	v_or_b32_e32 v18, 8, v9
	v_or_b32_e32 v9, 12, v9
	v_xor_b32_e32 v15, v7, v14
	v_xor_b32_e32 v16, v1, v14
	v_xor_b32_e32 v17, v10, v14
	v_xor_b32_e32 v14, v12, v14
	v_xor_b32_e32 v19, v7, v18
	v_xor_b32_e32 v20, v1, v18
	v_xor_b32_e32 v21, v10, v18
	v_xor_b32_e32 v18, v12, v18
	v_xor_b32_e32 v7, v7, v9
	v_xor_b32_e32 v1, v1, v9
	v_xor_b32_e32 v10, v10, v9
	v_xor_b32_e32 v9, v12, v9
	v_and_or_b32 v12, v0, 60, v5
	v_lshlrev_b32_e32 v5, 1, v5
	v_lshl_or_b32 v6, v6, 3, v5
	v_add_u32_e32 v40, s5, v6
	v_lshl_or_b32 v6, v11, 3, v5
	v_add_u32_e32 v41, s5, v6
	v_lshl_or_b32 v6, v13, 3, v5
	v_add_u32_e32 v42, s5, v6
	v_lshl_or_b32 v6, v15, 3, v5
	v_add_u32_e32 v43, s5, v6
	v_lshl_or_b32 v6, v16, 3, v5
	v_add_u32_e32 v44, s5, v6
	v_lshl_or_b32 v6, v17, 3, v5
	v_add_u32_e32 v45, s5, v6
	v_lshl_or_b32 v6, v14, 3, v5
	v_add_u32_e32 v46, s5, v6
	v_lshl_or_b32 v6, v19, 3, v5
	v_lshl_or_b32 v1, v1, 3, v5
	v_add_u32_e32 v47, s5, v6
	v_lshl_or_b32 v6, v20, 3, v5
	v_add_u32_e32 v52, s5, v1
	v_lshl_or_b32 v1, v10, 3, v5
	v_add_u32_e32 v48, s5, v6
	v_lshl_or_b32 v6, v21, 3, v5
	v_add_u32_e32 v53, s5, v1
	v_lshl_or_b32 v1, v9, 3, v5
	v_add_u32_e32 v49, s5, v6
	v_lshl_or_b32 v6, v18, 3, v5
	v_add_u32_e32 v54, s5, v1
	v_or_b32_e32 v1, 4, v33
	v_add_u32_e32 v50, s5, v6
	v_lshl_or_b32 v6, v7, 3, v5
	v_xor_b32_e32 v1, v1, v8
	v_lshl_add_u32 v39, v12, 1, s5
	v_add_u32_e32 v51, s5, v6
	v_lshl_or_b32 v1, v1, 3, v2
	s_lshl_b32 s5, s6, 7
	v_add_u32_e32 v55, 0, v1
	v_lshl_add_u32 v1, v3, 11, s5
	v_lshl_or_b32 v56, v4, 3, v1
	v_mov_b32_e32 v1, 0
	s_waitcnt lgkmcnt(0)
	s_mov_b64 s[2:3], s[10:11]
	s_mov_b32 s5, 0
	s_mov_b32 s11, 0x20000
	s_mov_b32 s10, -1
	s_mov_b32 s7, 0x5040100
	v_mov_b32_e32 v2, v1
	v_mov_b32_e32 v3, v1
	v_mov_b32_e32 v4, v1
	v_mov_b32_e32 v5, v1
	v_mov_b32_e32 v6, v1
	v_mov_b32_e32 v7, v1
	v_mov_b32_e32 v8, v1
	v_mov_b32_e32 v9, v1
	v_mov_b32_e32 v10, v1
	v_mov_b32_e32 v11, v1
	v_mov_b32_e32 v12, v1
	v_mov_b32_e32 v13, v1
	v_mov_b32_e32 v14, v1
	v_mov_b32_e32 v15, v1
	v_mov_b32_e32 v16, v1
	v_mov_b32_e32 v17, v1
	v_mov_b32_e32 v18, v1
	v_mov_b32_e32 v19, v1
	v_mov_b32_e32 v20, v1
	v_mov_b32_e32 v21, v1
	v_mov_b32_e32 v22, v1
	v_mov_b32_e32 v23, v1
	v_mov_b32_e32 v24, v1
	v_mov_b32_e32 v25, v1
	v_mov_b32_e32 v26, v1
	v_mov_b32_e32 v27, v1
	v_mov_b32_e32 v28, v1
	v_mov_b32_e32 v29, v1
	v_mov_b32_e32 v30, v1
	v_mov_b32_e32 v31, v1
	v_mov_b32_e32 v32, v1
.LBB0_1:                                ; =>This Inner Loop Header: Depth=1
	s_mov_b64 s[14:15], s[10:11]
	s_mov_b64 s[12:13], s[8:9]
	v_add_u32_e32 v65, 0x8000, v34
	v_add_u32_e32 v66, 0x10000, v34
	v_add_u32_e32 v67, 0x18000, v34
	v_add_u32_e32 v73, s5, v56
	s_mov_b32 s12, s2
	s_mov_b32 s13, s3
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
	buffer_load_dwordx2 v[57:58], v34, s[8:11], 0 offen
	buffer_load_dwordx2 v[59:60], v65, s[8:11], 0 offen
	buffer_load_dwordx2 v[61:62], v66, s[8:11], 0 offen
	buffer_load_dwordx2 v[63:64], v67, s[8:11], 0 offen
	v_add_u32_e32 v74, 0x4000, v73
	v_add_u32_e32 v75, 0x8000, v73
	v_add_u32_e32 v76, 0xc000, v73
	buffer_load_dwordx2 v[65:66], v73, s[12:15], 0 offen
	buffer_load_dwordx2 v[67:68], v74, s[12:15], 0 offen
	buffer_load_dwordx2 v[69:70], v75, s[12:15], 0 offen
	buffer_load_dwordx2 v[71:72], v76, s[12:15], 0 offen
	s_add_i32 s5, s5, 0x10000
	s_cmp_eq_u32 s5, 0x200000
	v_add_u32_e32 v34, 64, v34
	s_waitcnt vmcnt(6)
	ds_write2st64_b64 v35, v[57:58], v[59:60] offset1:2
	s_waitcnt vmcnt(4)
	ds_write2st64_b64 v35, v[61:62], v[63:64] offset0:4 offset1:6
	s_waitcnt vmcnt(3)
	ds_write_b64 v36, v[65:66]
	s_waitcnt vmcnt(2)
	ds_write_b64 v37, v[67:68] offset:1024
	s_waitcnt vmcnt(1)
	ds_write_b64 v36, v[69:70] offset:2048
	s_waitcnt vmcnt(0)
	ds_write_b64 v37, v[71:72] offset:3072
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
	ds_read_u16 v57, v39
	ds_read_u16 v58, v40 offset:128
	ds_read_u16 v59, v45 offset:256
	ds_read_u16 v60, v50 offset:384
	ds_read_u16 v61, v44 offset:2176
	ds_read_u16 v62, v44 offset:128
	ds_read_u16 v63, v42 offset:2432
	ds_read_u16 v64, v42 offset:384
	ds_read_u16 v73, v41 offset:2304
	ds_read_u16 v79, v51 offset:2048
	ds_read_u16 v77, v47 offset:2048
	ds_read_u16 v69, v47
	ds_read_u16 v75, v43 offset:2048
	ds_read_u16 v67, v43
	ds_read_u16 v76, v39 offset:2048
	ds_read_u16 v65, v41 offset:256
	ds_read_u16 v78, v40 offset:2176
	ds_read_u16 v80, v49 offset:2304
	ds_read_u16 v70, v49 offset:256
	ds_read_u16 v81, v48 offset:2176
	ds_read_u16 v71, v48 offset:128
	ds_read_u16 v82, v46 offset:2432
	ds_read_u16 v68, v46 offset:384
	ds_read_u16 v83, v45 offset:2304
	ds_read_u16 v84, v54 offset:2432
	s_waitcnt lgkmcnt(9)
	v_perm_b32 v66, v64, v65, s7
	v_perm_b32 v65, v58, v57, s7
	ds_read_u16 v64, v53 offset:2304
	ds_read_u16 v57, v53 offset:256
	s_waitcnt lgkmcnt(4)
	v_perm_b32 v68, v68, v59, s7
	v_perm_b32 v67, v62, v67, s7
	ds_read_u16 v62, v52 offset:2176
	ds_read_u16 v85, v50 offset:2432
	ds_read_u16 v58, v54 offset:384
	ds_read_u16 v59, v51
	v_perm_b32 v70, v60, v70, s7
	v_perm_b32 v69, v71, v69, s7
	v_perm_b32 v74, v63, v73, s7
	s_waitcnt lgkmcnt(1)
	v_perm_b32 v72, v58, v57, s7
	ds_read_u16 v57, v52 offset:128
	v_perm_b32 v73, v78, v76, s7
	v_perm_b32 v75, v61, v75, s7
	v_perm_b32 v78, v85, v80, s7
	v_perm_b32 v80, v84, v64, s7
	s_waitcnt lgkmcnt(0)
	v_perm_b32 v71, v57, v59, s7
	ds_read2st64_b64 v[57:60], v38 offset1:2
	v_perm_b32 v79, v62, v79, s7
	ds_read2st64_b64 v[61:64], v55 offset1:2
	v_perm_b32 v76, v82, v83, s7
	v_perm_b32 v77, v81, v77, s7
	s_waitcnt lgkmcnt(1)
	v_mmac_f32_16x16x16_f16 v[29:32], v[57:58], v[65:66], v[29:32]
	v_mmac_f32_16x16x16_f16 v[13:16], v[59:60], v[65:66], v[13:16]
	v_mmac_f32_16x16x16_f16 v[25:28], v[57:58], v[67:68], v[25:28]
	v_mmac_f32_16x16x16_f16 v[9:12], v[59:60], v[67:68], v[9:12]
	v_mmac_f32_16x16x16_f16 v[21:24], v[57:58], v[69:70], v[21:24]
	v_mmac_f32_16x16x16_f16 v[5:8], v[59:60], v[69:70], v[5:8]
	v_mmac_f32_16x16x16_f16 v[17:20], v[57:58], v[71:72], v[17:20]
	v_mmac_f32_16x16x16_f16 v[1:4], v[59:60], v[71:72], v[1:4]
	s_waitcnt lgkmcnt(0)
	v_mmac_f32_16x16x16_f16 v[29:32], v[61:62], v[73:74], v[29:32]
	v_mmac_f32_16x16x16_f16 v[13:16], v[63:64], v[73:74], v[13:16]
	v_mmac_f32_16x16x16_f16 v[25:28], v[61:62], v[75:76], v[25:28]
	v_mmac_f32_16x16x16_f16 v[9:12], v[63:64], v[75:76], v[9:12]
	v_mmac_f32_16x16x16_f16 v[21:24], v[61:62], v[77:78], v[21:24]
	v_mmac_f32_16x16x16_f16 v[5:8], v[63:64], v[77:78], v[5:8]
	v_mmac_f32_16x16x16_f16 v[17:20], v[61:62], v[79:80], v[17:20]
	v_mmac_f32_16x16x16_f16 v[1:4], v[63:64], v[79:80], v[1:4]
	s_cbranch_scc0 .LBB0_1
; %bb.2:
	s_lshl_b32 s2, s6, 6
	v_lshlrev_b32_e32 v34, 9, v0
	v_lshlrev_b32_e32 v0, 10, v0
	v_and_b32_e32 v34, 0x8000, v34
	v_and_b32_e32 v0, 0x3c00, v0
	s_add_i32 s2, s2, s4
	v_cvt_f16_f32_e32 v29, v29
	v_cvt_f16_f32_e32 v30, v30
	v_cvt_f16_f32_e32 v25, v25
	v_add3_u32 v0, s2, v34, v0
	v_cvt_f16_f32_e32 v31, v31
	v_or_b32_e32 v0, v0, v33
	s_mov_b32 s3, 0x20000
	s_mov_b32 s2, -1
	v_lshlrev_b32_e32 v0, 1, v0
	buffer_store_short v29, v0, s[0:3], 0 offen
	v_cvt_f16_f32_e32 v29, v32
	buffer_store_short v30, v0, s[0:3], 0 offen offset:8
	buffer_store_short v31, v0, s[0:3], 0 offen offset:16
	v_cvt_f16_f32_e32 v26, v26
	buffer_store_short v25, v0, s[0:3], 0 offen offset:32
	v_cvt_f16_f32_e32 v25, v28
	v_cvt_f16_f32_e32 v21, v21
	v_cvt_f16_f32_e32 v22, v22
	v_cvt_f16_f32_e32 v17, v17
	v_cvt_f16_f32_e32 v27, v27
	v_cvt_f16_f32_e32 v23, v23
	buffer_store_short v29, v0, s[0:3], 0 offen offset:24
	buffer_store_short v26, v0, s[0:3], 0 offen offset:40
	buffer_store_short v27, v0, s[0:3], 0 offen offset:48
	buffer_store_short v25, v0, s[0:3], 0 offen offset:56
	buffer_store_short v21, v0, s[0:3], 0 offen offset:64
	v_cvt_f16_f32_e32 v21, v24
	buffer_store_short v22, v0, s[0:3], 0 offen offset:72
	buffer_store_short v23, v0, s[0:3], 0 offen offset:80
	v_cvt_f16_f32_e32 v18, v18
	buffer_store_short v17, v0, s[0:3], 0 offen offset:96
	v_cvt_f16_f32_e32 v17, v20
	v_cvt_f16_f32_e32 v19, v19
	v_cvt_f16_f32_e32 v13, v13
	v_cvt_f16_f32_e32 v14, v14
	buffer_store_short v21, v0, s[0:3], 0 offen offset:88
	buffer_store_short v18, v0, s[0:3], 0 offen offset:104
	buffer_store_short v19, v0, s[0:3], 0 offen offset:112
	buffer_store_short v17, v0, s[0:3], 0 offen offset:120
	v_add_u32_e32 v0, 0x8000, v0
	buffer_store_short v13, v0, s[0:3], 0 offen
	v_or_b32_e32 v13, 8, v0
	v_cvt_f16_f32_e32 v15, v15
	buffer_store_short v14, v13, s[0:3], 0 offen
	v_cvt_f16_f32_e32 v14, v16
	v_cvt_f16_f32_e32 v9, v9
	v_or_b32_e32 v13, 16, v0
	v_cvt_f16_f32_e32 v10, v10
	buffer_store_short v15, v13, s[0:3], 0 offen
	v_or_b32_e32 v13, 24, v0
	buffer_store_short v14, v13, s[0:3], 0 offen
	v_or_b32_e32 v13, 32, v0
	buffer_store_short v9, v13, s[0:3], 0 offen
	v_or_b32_e32 v9, 40, v0
	v_cvt_f16_f32_e32 v11, v11
	buffer_store_short v10, v9, s[0:3], 0 offen
	v_cvt_f16_f32_e32 v10, v12
	v_cvt_f16_f32_e32 v5, v5
	v_or_b32_e32 v9, 48, v0
	v_cvt_f16_f32_e32 v6, v6
	buffer_store_short v11, v9, s[0:3], 0 offen
	v_or_b32_e32 v9, 56, v0
	buffer_store_short v10, v9, s[0:3], 0 offen
	v_or_b32_e32 v9, 64, v0
	buffer_store_short v5, v9, s[0:3], 0 offen
	v_or_b32_e32 v5, 0x48, v0
	v_cvt_f16_f32_e32 v7, v7
	buffer_store_short v6, v5, s[0:3], 0 offen
	v_cvt_f16_f32_e32 v6, v8
	v_cvt_f16_f32_e32 v1, v1
	v_or_b32_e32 v5, 0x50, v0
	v_cvt_f16_f32_e32 v2, v2
	buffer_store_short v7, v5, s[0:3], 0 offen
	v_or_b32_e32 v5, 0x58, v0
	buffer_store_short v6, v5, s[0:3], 0 offen
	v_or_b32_e32 v5, 0x60, v0
	buffer_store_short v1, v5, s[0:3], 0 offen
	v_or_b32_e32 v1, 0x68, v0
	v_cvt_f16_f32_e32 v3, v3
	buffer_store_short v2, v1, s[0:3], 0 offen
	v_cvt_f16_f32_e32 v1, v4
	v_or_b32_e32 v2, 0x70, v0
	v_or_b32_e32 v0, 0x78, v0
	buffer_store_short v3, v2, s[0:3], 0 offen
	buffer_store_short v1, v0, s[0:3], 0 offen
	s_endpgm
	.section	.rodata,#alloc
	.p2align	6, 0x0
	.amdhsa_kernel gemm_kernel
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 24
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
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 86
		.amdhsa_next_free_sgpr 16
		.amdhsa_reserve_vcc 0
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
	.size	gemm_kernel, .Lfunc_end0-gemm_kernel
                                        ; -- End function
	.section	.AMDGPU.csdata
; Kernel info:
; codeLenInByte = 2068
; NumSgprs: 20
; NumVgprs: 86
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 2
; VGPRBlocks: 21
; NumSGPRsForWavesPerEU: 20
; NumVGPRsForWavesPerEU: 86
; Occupancy: 2
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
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
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
    .fp64_status:    0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 24
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 128
    .name:           gemm_kernel
    .private_segment_fixed_size: 0
    .sgpr_count:     20
    .sgpr_spill_count: 0
    .symbol:         gemm_kernel.kd
    .vgpr_count:     86
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   'amdgcn-amd-amdhsa--gfx936:sramecc+'
amdhsa.version:
  - 1
  - 1
...

	.end_amdgpu_metadata
