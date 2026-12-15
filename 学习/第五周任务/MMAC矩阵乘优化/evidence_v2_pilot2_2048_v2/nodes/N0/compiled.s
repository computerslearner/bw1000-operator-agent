	.text
	.amdgcn_target "amdgcn-amd-amdhsa--gfx936:sramecc+"
	.protected	_Z21mmac_2048_base_kernelPK6__halfS1_PS_iii ; -- Begin function _Z21mmac_2048_base_kernelPK6__halfS1_PS_iii
	.globl	_Z21mmac_2048_base_kernelPK6__halfS1_PS_iii
	.p2align	8
	.type	_Z21mmac_2048_base_kernelPK6__halfS1_PS_iii,@function
_Z21mmac_2048_base_kernelPK6__halfS1_PS_iii: ; @_Z21mmac_2048_base_kernelPK6__halfS1_PS_iii
; %bb.0:
	s_load_dwordx4 s[0:3], s[4:5], 0x18
	s_waitcnt lgkmcnt(0)
	s_cmpk_gt_i32 s0, 0xff
	s_cbranch_scc0 .LBB0_2
; %bb.1:
	s_ashr_i32 s3, s2, 31
	s_lshr_b32 s3, s3, 24
	s_add_i32 s3, s2, s3
	s_ashr_i32 s8, s3, 8
	s_lshl_b32 s9, s8, 3
	s_ashr_i32 s3, s3, 31
	s_add_i32 s10, s9, s3
	s_xor_b32 s10, s10, s3
	v_cvt_f32_u32_e32 v1, s10
	s_mul_i32 s8, s8, s7
	s_add_i32 s8, s8, s6
	s_ashr_i32 s11, s8, 31
	v_rcp_iflag_f32_e32 v1, v1
	s_add_i32 s12, s8, s11
	s_xor_b32 s3, s11, s3
	s_sub_i32 s13, 0, s10
	v_mul_f32_e32 v1, 0x4f7ffffe, v1
	v_cvt_u32_f32_e32 v1, v1
	s_xor_b32 s11, s12, s11
	s_lshr_b32 s0, s0, 7
	v_readfirstlane_b32 s12, v1
	s_mul_i32 s13, s13, s12
	s_mul_hi_u32 s13, s12, s13
	s_add_i32 s12, s12, s13
	s_mul_hi_u32 s12, s11, s12
	s_mul_i32 s13, s12, s10
	s_sub_i32 s11, s11, s13
	s_add_i32 s13, s12, 1
	s_sub_i32 s14, s11, s10
	s_cmp_ge_u32 s11, s10
	s_cselect_b32 s12, s13, s12
	s_cselect_b32 s11, s14, s11
	s_add_i32 s13, s12, 1
	s_cmp_ge_u32 s11, s10
	s_cselect_b32 s10, s13, s12
	s_xor_b32 s10, s10, s3
	s_sub_i32 s3, s10, s3
	s_lshl_b32 s10, s3, 3
	s_sub_i32 s0, s0, s10
	s_min_i32 s0, s0, 8
	s_ashr_i32 s11, s0, 31
	s_add_i32 s12, s0, s11
	s_xor_b32 s12, s12, s11
	v_cvt_f32_u32_e32 v1, s12
	s_mul_i32 s3, s3, s9
	s_sub_i32 s8, s8, s3
	s_ashr_i32 s3, s8, 31
	v_rcp_iflag_f32_e32 v1, v1
	s_add_i32 s9, s8, s3
	s_xor_b32 s11, s3, s11
	s_xor_b32 s3, s9, s3
	v_mul_f32_e32 v1, 0x4f7ffffe, v1
	v_cvt_u32_f32_e32 v1, v1
	s_sub_i32 s9, 0, s12
	v_readfirstlane_b32 s13, v1
	s_mul_i32 s9, s9, s13
	s_mul_hi_u32 s9, s13, s9
	s_add_i32 s13, s13, s9
	s_mul_hi_u32 s9, s3, s13
	s_mul_i32 s13, s9, s12
	s_sub_i32 s3, s3, s13
	s_add_i32 s13, s9, 1
	s_sub_i32 s14, s3, s12
	s_cmp_ge_u32 s3, s12
	s_cselect_b32 s9, s13, s9
	s_cselect_b32 s3, s14, s3
	s_add_i32 s13, s9, 1
	s_cmp_ge_u32 s3, s12
	s_cselect_b32 s3, s13, s9
	s_xor_b32 s3, s3, s11
	s_sub_i32 s3, s3, s11
	s_mul_i32 s0, s3, s0
	s_sub_i32 s0, s8, s0
	s_add_i32 s0, s10, s0
	s_cbranch_execz .LBB0_3
	s_branch .LBB0_4
.LBB0_2:
                                        ; implicit-def: $sgpr3
                                        ; implicit-def: $sgpr0
.LBB0_3:
	s_mov_b32 s0, s7
	s_mov_b32 s3, s6
.LBB0_4:
	s_cmp_gt_i32 s1, 31
	v_lshlrev_b32_e32 v67, 3, v0
	s_cbranch_scc1 .LBB0_6
; %bb.5:
	s_mov_b64 s[6:7], 0
	s_mov_b32 s10, 0
	s_branch .LBB0_7
.LBB0_6:
	s_mov_b64 s[6:7], -1
                                        ; implicit-def: $sgpr10
                                        ; implicit-def: $vgpr67
.LBB0_7:
	s_load_dwordx2 s[8:9], s[4:5], 0x10
	s_lshl_b32 s0, s0, 7
	s_lshl_b32 s3, s3, 8
	s_andn2_b64 vcc, exec, s[6:7]
	v_mov_b32_e32 v64, s10
	v_mov_b32_e32 v63, s10
	v_mov_b32_e32 v62, s10
	v_mov_b32_e32 v61, s10
	v_mov_b32_e32 v60, s10
	v_mov_b32_e32 v59, s10
	v_mov_b32_e32 v58, s10
	v_mov_b32_e32 v57, s10
	v_mov_b32_e32 v56, s10
	v_mov_b32_e32 v55, s10
	v_mov_b32_e32 v54, s10
	v_mov_b32_e32 v53, s10
	v_mov_b32_e32 v52, s10
	v_mov_b32_e32 v51, s10
	v_mov_b32_e32 v50, s10
	v_mov_b32_e32 v49, s10
	v_mov_b32_e32 v48, s10
	v_mov_b32_e32 v47, s10
	v_mov_b32_e32 v46, s10
	v_mov_b32_e32 v45, s10
	v_mov_b32_e32 v44, s10
	v_mov_b32_e32 v43, s10
	v_mov_b32_e32 v42, s10
	v_mov_b32_e32 v41, s10
	v_mov_b32_e32 v40, s10
	v_mov_b32_e32 v39, s10
	v_mov_b32_e32 v38, s10
	v_mov_b32_e32 v37, s10
	v_mov_b32_e32 v36, s10
	v_mov_b32_e32 v35, s10
	v_mov_b32_e32 v34, s10
	v_mov_b32_e32 v33, s10
	v_mov_b32_e32 v32, s10
	v_mov_b32_e32 v31, s10
	v_mov_b32_e32 v30, s10
	v_mov_b32_e32 v29, s10
	v_mov_b32_e32 v28, s10
	v_mov_b32_e32 v27, s10
	v_mov_b32_e32 v26, s10
	v_mov_b32_e32 v25, s10
	v_mov_b32_e32 v24, s10
	v_mov_b32_e32 v23, s10
	v_mov_b32_e32 v22, s10
	v_mov_b32_e32 v21, s10
	v_mov_b32_e32 v20, s10
	v_mov_b32_e32 v19, s10
	v_mov_b32_e32 v18, s10
	v_mov_b32_e32 v17, s10
	v_mov_b32_e32 v16, s10
	v_mov_b32_e32 v15, s10
	v_mov_b32_e32 v14, s10
	v_mov_b32_e32 v13, s10
	v_mov_b32_e32 v12, s10
	v_mov_b32_e32 v11, s10
	v_mov_b32_e32 v10, s10
	v_mov_b32_e32 v9, s10
	v_mov_b32_e32 v8, s10
	v_mov_b32_e32 v7, s10
	v_mov_b32_e32 v6, s10
	v_mov_b32_e32 v5, s10
	v_mov_b32_e32 v4, s10
	v_mov_b32_e32 v3, s10
	v_mov_b32_e32 v2, s10
	v_mov_b32_e32 v1, s10
	v_lshrrev_b32_e32 v68, 8, v0
	v_and_b32_e32 v70, 0xc0, v0
	v_and_b32_e32 v69, 15, v0
	v_bfe_u32 v71, v0, 4, 2
	s_cbranch_vccnz .LBB0_10
; %bb.8:
	v_lshrrev_b32_e32 v5, 2, v0
	v_add_u32_e32 v1, s0, v5
	v_mul_lo_u32 v1, v1, s1
	s_load_dwordx4 s[4:7], s[4:5], 0x0
	v_lshlrev_b32_e32 v67, 3, v0
	v_and_b32_e32 v65, 24, v67
	v_ashrrev_i32_e32 v2, 31, v1
	v_lshlrev_b64 v[1:2], 1, v[1:2]
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v6, s5
	v_add_co_u32_e32 v72, vcc, s4, v1
	v_lshlrev_b32_e32 v1, 1, v65
	s_movk_i32 s4, 0x48
	v_mad_u32_u24 v74, v5, s4, v1
	v_lshlrev_b32_e32 v1, 2, v0
	v_addc_co_u32_e32 v73, vcc, v6, v2, vcc
	v_lshrrev_b32_e32 v5, 6, v0
	v_and_b32_e32 v6, 0xfc, v1
	v_bfe_u32 v7, v0, 2, 2
	v_mov_b32_e32 v9, 0x2400
	v_lshlrev_b32_e32 v75, 2, v5
	v_or_b32_e32 v8, v7, v6
	v_lshl_add_u32 v5, v5, 11, v9
	v_or_b32_e32 v1, s3, v6
	v_lshl_add_u32 v76, v8, 3, v5
	v_or_b32_e32 v8, 1, v6
	v_ashrrev_i32_e32 v2, 31, v1
	v_xor_b32_e32 v8, v8, v7
	v_lshl_add_u32 v77, v8, 3, v5
	v_or_b32_e32 v8, 2, v6
	v_or_b32_e32 v6, 3, v6
	v_lshlrev_b64 v[1:2], 1, v[1:2]
	v_xor_b32_e32 v8, v8, v7
	v_xor_b32_e32 v6, v6, v7
	v_lshl_or_b32 v3, v68, 6, v69
	v_or_b32_e32 v4, v70, v69
	v_lshl_add_u32 v78, v8, 3, v5
	v_lshl_add_u32 v79, v6, 3, v5
	v_mov_b32_e32 v5, s7
	v_add_co_u32_e32 v80, vcc, s6, v1
	v_lshlrev_b32_e32 v1, 3, v71
	v_addc_co_u32_e32 v81, vcc, v5, v2, vcc
	v_mad_u32_u24 v82, v3, s4, v1
	v_lshl_or_b32 v1, v71, 11, v9
	v_xor_b32_e32 v2, 17, v4
	v_lshl_add_u32 v84, v2, 3, v1
	v_xor_b32_e32 v2, 34, v4
	v_lshl_add_u32 v85, v2, 3, v1
	v_xor_b32_e32 v2, 51, v4
	v_lshl_add_u32 v83, v4, 3, v1
	v_lshl_add_u32 v86, v2, 3, v1
	v_or_b32_e32 v1, 1, v75
	s_ashr_i32 s10, s1, 31
	v_mul_lo_u32 v87, s2, v1
	s_lshr_b32 s10, s10, 27
	s_add_i32 s10, s1, s10
	v_mov_b32_e32 v66, 0
	s_ashr_i32 s1, s10, 5
	s_lshl_b32 s4, s2, 5
	s_mov_b32 s5, 0
	s_mov_b32 s6, 0x5040100
	s_mov_b32 s7, 0x7060302
	s_mov_b32 s10, 0
	v_mov_b32_e32 v1, v66
	v_mov_b32_e32 v2, v66
	v_mov_b32_e32 v3, v66
	v_mov_b32_e32 v4, v66
	v_mov_b32_e32 v5, v66
	v_mov_b32_e32 v6, v66
	v_mov_b32_e32 v7, v66
	v_mov_b32_e32 v8, v66
	v_mov_b32_e32 v9, v66
	v_mov_b32_e32 v10, v66
	v_mov_b32_e32 v11, v66
	v_mov_b32_e32 v12, v66
	v_mov_b32_e32 v13, v66
	v_mov_b32_e32 v14, v66
	v_mov_b32_e32 v15, v66
	v_mov_b32_e32 v16, v66
	v_mov_b32_e32 v17, v66
	v_mov_b32_e32 v18, v66
	v_mov_b32_e32 v19, v66
	v_mov_b32_e32 v20, v66
	v_mov_b32_e32 v21, v66
	v_mov_b32_e32 v22, v66
	v_mov_b32_e32 v23, v66
	v_mov_b32_e32 v24, v66
	v_mov_b32_e32 v25, v66
	v_mov_b32_e32 v26, v66
	v_mov_b32_e32 v27, v66
	v_mov_b32_e32 v28, v66
	v_mov_b32_e32 v29, v66
	v_mov_b32_e32 v30, v66
	v_mov_b32_e32 v31, v66
	v_mov_b32_e32 v32, v66
	v_mov_b32_e32 v33, v66
	v_mov_b32_e32 v34, v66
	v_mov_b32_e32 v35, v66
	v_mov_b32_e32 v36, v66
	v_mov_b32_e32 v37, v66
	v_mov_b32_e32 v38, v66
	v_mov_b32_e32 v39, v66
	v_mov_b32_e32 v40, v66
	v_mov_b32_e32 v41, v66
	v_mov_b32_e32 v42, v66
	v_mov_b32_e32 v43, v66
	v_mov_b32_e32 v44, v66
	v_mov_b32_e32 v45, v66
	v_mov_b32_e32 v46, v66
	v_mov_b32_e32 v47, v66
	v_mov_b32_e32 v48, v66
	v_mov_b32_e32 v49, v66
	v_mov_b32_e32 v50, v66
	v_mov_b32_e32 v51, v66
	v_mov_b32_e32 v52, v66
	v_mov_b32_e32 v53, v66
	v_mov_b32_e32 v54, v66
	v_mov_b32_e32 v55, v66
	v_mov_b32_e32 v56, v66
	v_mov_b32_e32 v57, v66
	v_mov_b32_e32 v58, v66
	v_mov_b32_e32 v59, v66
	v_mov_b32_e32 v60, v66
	v_mov_b32_e32 v61, v66
	v_mov_b32_e32 v62, v66
	v_mov_b32_e32 v63, v66
	v_mov_b32_e32 v64, v66
	v_add_u32_e32 v88, 0x800, v82
.LBB0_9:                                ; =>This Inner Loop Header: Depth=1
	v_lshlrev_b64 v[89:90], 1, v[65:66]
	v_lshl_or_b32 v92, s10, 5, v75
	v_add_u32_e32 v91, s5, v87
	v_mul_lo_u32 v93, v92, s2
	v_ashrrev_i32_e32 v92, 31, v91
	v_add_u32_e32 v94, s2, v91
	v_add_co_u32_e32 v89, vcc, v72, v89
	v_lshlrev_b64 v[91:92], 1, v[91:92]
	v_addc_co_u32_e32 v90, vcc, v73, v90, vcc
	v_ashrrev_i32_e32 v95, 31, v94
	v_add_u32_e32 v96, s2, v94
	v_lshlrev_b64 v[98:99], 1, v[94:95]
	v_add_co_u32_e32 v91, vcc, v80, v91
	v_ashrrev_i32_e32 v97, 31, v96
	v_addc_co_u32_e32 v92, vcc, v81, v92, vcc
	v_lshlrev_b64 v[95:96], 1, v[96:97]
	v_add_co_u32_e32 v97, vcc, v80, v98
	v_ashrrev_i32_e32 v94, 31, v93
	v_addc_co_u32_e32 v98, vcc, v81, v99, vcc
	v_lshlrev_b64 v[93:94], 1, v[93:94]
	v_add_co_u32_e32 v95, vcc, v80, v95
	v_addc_co_u32_e32 v96, vcc, v81, v96, vcc
	v_add_co_u32_e32 v93, vcc, v80, v93
	v_addc_co_u32_e32 v94, vcc, v81, v94, vcc
	global_load_dwordx2 v[93:94], v[93:94], off
	s_nop 0
	global_load_dwordx2 v[99:100], v[91:92], off
	s_nop 0
	global_load_dwordx2 v[97:98], v[97:98], off
	s_nop 0
	global_load_dwordx2 v[95:96], v[95:96], off
	s_nop 0
	global_load_dwordx4 v[89:92], v[89:90], off
	s_add_i32 s10, s10, 1
	s_add_i32 s1, s1, -1
	s_add_i32 s5, s5, s4
	v_add_u32_e32 v65, 32, v65
	s_cmp_eq_u32 s1, 0
	s_waitcnt vmcnt(3)
	v_perm_b32 v101, v100, v94, s6
	s_waitcnt vmcnt(1)
	v_perm_b32 v102, v96, v98, s6
	s_waitcnt vmcnt(0)
	ds_write2_b64 v74, v[89:90], v[91:92] offset1:1
	v_perm_b32 v89, v99, v93, s6
	v_perm_b32 v90, v95, v97, s6
	v_perm_b32 v91, v99, v93, s7
	v_perm_b32 v92, v95, v97, s7
	v_perm_b32 v93, v100, v94, s7
	v_perm_b32 v94, v96, v98, s7
	ds_write_b64 v76, v[89:90]
	ds_write_b64 v77, v[91:92]
	ds_write_b64 v78, v[101:102]
	ds_write_b64 v79, v[93:94]
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
	ds_read2_b64 v[89:92], v82 offset0:144 offset1:148
	ds_read2_b64 v[93:96], v88 offset0:32 offset1:36
	ds_read2_b64 v[97:100], v88 offset0:176 offset1:180
	ds_read2st64_b64 v[101:104], v83 offset1:16
	ds_read2st64_b64 v[105:108], v84 offset1:16
	ds_read2st64_b64 v[109:112], v85 offset1:16
	ds_read2_b64 v[113:116], v82 offset1:4
	ds_read2st64_b64 v[117:120], v86 offset1:16
	s_waitcnt lgkmcnt(4)
	v_mmac_f32_16x16x16_f16 v[45:48], v[89:90], v[101:102], v[45:48]
	s_waitcnt lgkmcnt(3)
	v_mmac_f32_16x16x16_f16 v[41:44], v[89:90], v[105:106], v[41:44]
	s_waitcnt lgkmcnt(2)
	v_mmac_f32_16x16x16_f16 v[37:40], v[89:90], v[109:110], v[37:40]
	s_waitcnt lgkmcnt(1)
	v_mmac_f32_16x16x16_f16 v[61:64], v[113:114], v[101:102], v[61:64]
	v_mmac_f32_16x16x16_f16 v[57:60], v[113:114], v[105:106], v[57:60]
	v_mmac_f32_16x16x16_f16 v[53:56], v[113:114], v[109:110], v[53:56]
	s_waitcnt lgkmcnt(0)
	v_mmac_f32_16x16x16_f16 v[49:52], v[113:114], v[117:118], v[49:52]
	v_mmac_f32_16x16x16_f16 v[33:36], v[89:90], v[117:118], v[33:36]
	v_mmac_f32_16x16x16_f16 v[29:32], v[93:94], v[101:102], v[29:32]
	v_mmac_f32_16x16x16_f16 v[25:28], v[93:94], v[105:106], v[25:28]
	v_mmac_f32_16x16x16_f16 v[21:24], v[93:94], v[109:110], v[21:24]
	v_mmac_f32_16x16x16_f16 v[17:20], v[93:94], v[117:118], v[17:20]
	v_mmac_f32_16x16x16_f16 v[13:16], v[97:98], v[101:102], v[13:16]
	v_mmac_f32_16x16x16_f16 v[9:12], v[97:98], v[105:106], v[9:12]
	v_mmac_f32_16x16x16_f16 v[5:8], v[97:98], v[109:110], v[5:8]
	v_mmac_f32_16x16x16_f16 v[1:4], v[97:98], v[117:118], v[1:4]
	v_mmac_f32_16x16x16_f16 v[61:64], v[115:116], v[103:104], v[61:64]
	v_mmac_f32_16x16x16_f16 v[57:60], v[115:116], v[107:108], v[57:60]
	v_mmac_f32_16x16x16_f16 v[53:56], v[115:116], v[111:112], v[53:56]
	v_mmac_f32_16x16x16_f16 v[49:52], v[115:116], v[119:120], v[49:52]
	v_mmac_f32_16x16x16_f16 v[45:48], v[91:92], v[103:104], v[45:48]
	v_mmac_f32_16x16x16_f16 v[41:44], v[91:92], v[107:108], v[41:44]
	v_mmac_f32_16x16x16_f16 v[37:40], v[91:92], v[111:112], v[37:40]
	v_mmac_f32_16x16x16_f16 v[33:36], v[91:92], v[119:120], v[33:36]
	v_mmac_f32_16x16x16_f16 v[29:32], v[95:96], v[103:104], v[29:32]
	v_mmac_f32_16x16x16_f16 v[25:28], v[95:96], v[107:108], v[25:28]
	v_mmac_f32_16x16x16_f16 v[21:24], v[95:96], v[111:112], v[21:24]
	v_mmac_f32_16x16x16_f16 v[17:20], v[95:96], v[119:120], v[17:20]
	v_mmac_f32_16x16x16_f16 v[13:16], v[99:100], v[103:104], v[13:16]
	v_mmac_f32_16x16x16_f16 v[9:12], v[99:100], v[107:108], v[9:12]
	v_mmac_f32_16x16x16_f16 v[5:8], v[99:100], v[111:112], v[5:8]
	v_mmac_f32_16x16x16_f16 v[1:4], v[99:100], v[119:120], v[1:4]
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
	s_cbranch_scc0 .LBB0_9
.LBB0_10:
	v_or_b32_e32 v66, v70, v71
	v_cvt_f16_f32_e32 v70, v61
	v_cvt_f16_f32_e32 v57, v57
	v_cvt_f16_f32_e32 v53, v53
	v_cvt_f16_f32_e32 v62, v62
	v_cvt_f16_f32_e32 v58, v58
	v_cvt_f16_f32_e32 v54, v54
	v_cvt_f16_f32_e32 v49, v49
	v_lshlrev_b32_e32 v61, 9, v69
	v_lshlrev_b32_e32 v68, 13, v68
	v_lshlrev_b32_e32 v66, 1, v66
	v_cvt_f16_f32_e32 v63, v63
	v_cvt_f16_f32_e32 v59, v59
	v_cvt_f16_f32_e32 v55, v55
	v_cvt_f16_f32_e32 v50, v50
	v_lshrrev_b32_e32 v65, 5, v0
	v_or3_b32 v61, v68, v61, v66
	v_cvt_f16_f32_e32 v64, v64
	v_cvt_f16_f32_e32 v60, v60
	v_cvt_f16_f32_e32 v56, v56
	v_cvt_f16_f32_e32 v51, v51
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
	ds_write_b16 v61, v70
	ds_write_b16 v61, v62 offset:8
	ds_write_b16 v61, v63 offset:16
	ds_write_b16 v61, v64 offset:24
	ds_write_b16 v61, v57 offset:32
	ds_write_b16 v61, v58 offset:40
	ds_write_b16 v61, v59 offset:48
	ds_write_b16 v61, v60 offset:56
	ds_write_b16 v61, v53 offset:64
	ds_write_b16 v61, v54 offset:72
	ds_write_b16 v61, v55 offset:80
	ds_write_b16 v61, v56 offset:88
	v_cvt_f16_f32_e32 v52, v52
	v_add_u32_e32 v53, s0, v65
	ds_write_b16 v61, v49 offset:96
	ds_write_b16 v61, v50 offset:104
	ds_write_b16 v61, v51 offset:112
	ds_write_b16 v61, v52 offset:120
	v_mul_lo_u32 v49, s2, v53
	v_or_b32_e32 v51, 0xfffffe00, v0
	v_and_b32_e32 v0, 31, v0
	v_lshlrev_b32_e32 v0, 4, v0
	v_lshl_or_b32 v52, v65, 9, v0
	s_lshl_b32 s4, s2, 6
	s_mov_b64 s[0:1], 0
	v_mov_b32_e32 v0, v52
	v_mov_b32_e32 v54, v67
	v_mov_b32_e32 v55, v51
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
.LBB0_11:                               ; =>This Inner Loop Header: Depth=1
	v_ashrrev_i32_e32 v50, 31, v49
	v_and_b32_e32 v60, 0xf8, v54
	v_lshlrev_b64 v[62:63], 1, v[49:50]
	v_add_co_u32_e32 v55, vcc, 0x200, v55
	v_or_b32_e32 v64, s3, v60
	v_mov_b32_e32 v66, s9
	ds_read_b128 v[56:59], v0
	v_ashrrev_i32_e32 v65, 31, v64
	s_xor_b64 s[6:7], vcc, -1
	v_add_co_u32_e32 v50, vcc, s8, v62
	v_addc_co_u32_e32 v60, vcc, v66, v63, vcc
	v_lshlrev_b64 v[62:63], 1, v[64:65]
	s_and_b64 s[6:7], exec, s[6:7]
	v_add_co_u32_e32 v62, vcc, v50, v62
	v_add_u32_e32 v54, 0x1000, v54
	v_add_u32_e32 v0, 0x2000, v0
	v_add_u32_e32 v49, s4, v49
	s_or_b64 s[0:1], s[6:7], s[0:1]
	v_addc_co_u32_e32 v63, vcc, v60, v63, vcc
	s_waitcnt lgkmcnt(0)
	global_store_dwordx4 v[62:63], v[56:59], off
	s_andn2_b64 exec, exec, s[0:1]
	s_cbranch_execnz .LBB0_11
; %bb.12:
	s_or_b64 exec, exec, s[0:1]
	v_cvt_f16_f32_e32 v0, v45
	v_cvt_f16_f32_e32 v45, v46
	v_cvt_f16_f32_e32 v46, v47
	v_cvt_f16_f32_e32 v47, v48
	s_waitcnt vmcnt(0) lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
	ds_write_b16 v61, v0
	ds_write_b16 v61, v45 offset:8
	ds_write_b16 v61, v46 offset:16
	ds_write_b16 v61, v47 offset:24
	v_cvt_f16_f32_e32 v0, v41
	v_cvt_f16_f32_e32 v41, v42
	v_cvt_f16_f32_e32 v42, v43
	v_cvt_f16_f32_e32 v43, v44
	ds_write_b16 v61, v0 offset:32
	ds_write_b16 v61, v41 offset:40
	ds_write_b16 v61, v42 offset:48
	ds_write_b16 v61, v43 offset:56
	v_cvt_f16_f32_e32 v0, v37
	v_cvt_f16_f32_e32 v37, v38
	v_cvt_f16_f32_e32 v38, v39
	v_cvt_f16_f32_e32 v39, v40
	ds_write_b16 v61, v0 offset:64
	ds_write_b16 v61, v37 offset:72
	ds_write_b16 v61, v38 offset:80
	ds_write_b16 v61, v39 offset:88
	v_cvt_f16_f32_e32 v0, v33
	v_cvt_f16_f32_e32 v33, v34
	v_cvt_f16_f32_e32 v34, v35
	v_cvt_f16_f32_e32 v35, v36
	ds_write_b16 v61, v0 offset:96
	ds_write_b16 v61, v33 offset:104
	ds_write_b16 v61, v34 offset:112
	ds_write_b16 v61, v35 offset:120
	v_add_u32_e32 v0, 16, v53
	v_mul_lo_u32 v33, s2, v0
	s_mov_b64 s[0:1], 0
	v_mov_b32_e32 v0, v67
	v_mov_b32_e32 v35, v52
	v_mov_b32_e32 v36, v51
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
.LBB0_13:                               ; =>This Inner Loop Header: Depth=1
	v_ashrrev_i32_e32 v34, 31, v33
	v_and_b32_e32 v43, 0xf8, v0
	v_lshlrev_b64 v[41:42], 1, v[33:34]
	v_add_co_u32_e32 v36, vcc, 0x200, v36
	v_or_b32_e32 v43, s3, v43
	v_mov_b32_e32 v45, s9
	ds_read_b128 v[37:40], v35
	v_ashrrev_i32_e32 v44, 31, v43
	s_xor_b64 s[6:7], vcc, -1
	v_add_co_u32_e32 v34, vcc, s8, v41
	v_addc_co_u32_e32 v45, vcc, v45, v42, vcc
	v_lshlrev_b64 v[41:42], 1, v[43:44]
	s_and_b64 s[6:7], exec, s[6:7]
	v_add_co_u32_e32 v41, vcc, v34, v41
	v_add_u32_e32 v35, 0x2000, v35
	v_add_u32_e32 v0, 0x1000, v0
	v_add_u32_e32 v33, s4, v33
	s_or_b64 s[0:1], s[6:7], s[0:1]
	v_addc_co_u32_e32 v42, vcc, v45, v42, vcc
	s_waitcnt lgkmcnt(0)
	global_store_dwordx4 v[41:42], v[37:40], off
	s_andn2_b64 exec, exec, s[0:1]
	s_cbranch_execnz .LBB0_13
; %bb.14:
	s_or_b64 exec, exec, s[0:1]
	v_cvt_f16_f32_e32 v0, v29
	v_cvt_f16_f32_e32 v29, v30
	v_cvt_f16_f32_e32 v30, v31
	v_cvt_f16_f32_e32 v31, v32
	s_waitcnt vmcnt(0) lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
	ds_write_b16 v61, v0
	ds_write_b16 v61, v29 offset:8
	ds_write_b16 v61, v30 offset:16
	ds_write_b16 v61, v31 offset:24
	v_cvt_f16_f32_e32 v0, v25
	v_cvt_f16_f32_e32 v25, v26
	v_cvt_f16_f32_e32 v26, v27
	v_cvt_f16_f32_e32 v27, v28
	ds_write_b16 v61, v0 offset:32
	ds_write_b16 v61, v25 offset:40
	ds_write_b16 v61, v26 offset:48
	ds_write_b16 v61, v27 offset:56
	v_cvt_f16_f32_e32 v0, v21
	v_cvt_f16_f32_e32 v21, v22
	v_cvt_f16_f32_e32 v22, v23
	v_cvt_f16_f32_e32 v23, v24
	ds_write_b16 v61, v0 offset:64
	ds_write_b16 v61, v21 offset:72
	ds_write_b16 v61, v22 offset:80
	ds_write_b16 v61, v23 offset:88
	v_cvt_f16_f32_e32 v0, v17
	v_cvt_f16_f32_e32 v17, v18
	v_cvt_f16_f32_e32 v18, v19
	v_cvt_f16_f32_e32 v19, v20
	ds_write_b16 v61, v0 offset:96
	ds_write_b16 v61, v17 offset:104
	ds_write_b16 v61, v18 offset:112
	ds_write_b16 v61, v19 offset:120
	v_add_u32_e32 v0, 32, v53
	v_mul_lo_u32 v17, s2, v0
	s_mov_b64 s[0:1], 0
	v_mov_b32_e32 v0, v67
	v_mov_b32_e32 v19, v52
	v_mov_b32_e32 v20, v51
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
.LBB0_15:                               ; =>This Inner Loop Header: Depth=1
	v_ashrrev_i32_e32 v18, 31, v17
	v_and_b32_e32 v27, 0xf8, v0
	v_lshlrev_b64 v[25:26], 1, v[17:18]
	v_add_co_u32_e32 v20, vcc, 0x200, v20
	v_or_b32_e32 v27, s3, v27
	v_mov_b32_e32 v29, s9
	ds_read_b128 v[21:24], v19
	v_ashrrev_i32_e32 v28, 31, v27
	s_xor_b64 s[6:7], vcc, -1
	v_add_co_u32_e32 v18, vcc, s8, v25
	v_addc_co_u32_e32 v29, vcc, v29, v26, vcc
	v_lshlrev_b64 v[25:26], 1, v[27:28]
	s_and_b64 s[6:7], exec, s[6:7]
	v_add_co_u32_e32 v25, vcc, v18, v25
	v_add_u32_e32 v19, 0x2000, v19
	v_add_u32_e32 v0, 0x1000, v0
	v_add_u32_e32 v17, s4, v17
	s_or_b64 s[0:1], s[6:7], s[0:1]
	v_addc_co_u32_e32 v26, vcc, v29, v26, vcc
	s_waitcnt lgkmcnt(0)
	global_store_dwordx4 v[25:26], v[21:24], off
	s_andn2_b64 exec, exec, s[0:1]
	s_cbranch_execnz .LBB0_15
; %bb.16:
	s_or_b64 exec, exec, s[0:1]
	v_cvt_f16_f32_e32 v0, v13
	v_cvt_f16_f32_e32 v13, v14
	v_cvt_f16_f32_e32 v14, v15
	v_cvt_f16_f32_e32 v15, v16
	s_waitcnt vmcnt(0) lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
	ds_write_b16 v61, v0
	ds_write_b16 v61, v13 offset:8
	ds_write_b16 v61, v14 offset:16
	ds_write_b16 v61, v15 offset:24
	v_cvt_f16_f32_e32 v0, v9
	v_cvt_f16_f32_e32 v9, v10
	v_cvt_f16_f32_e32 v10, v11
	v_cvt_f16_f32_e32 v11, v12
	ds_write_b16 v61, v0 offset:32
	ds_write_b16 v61, v9 offset:40
	ds_write_b16 v61, v10 offset:48
	ds_write_b16 v61, v11 offset:56
	v_cvt_f16_f32_e32 v0, v5
	v_cvt_f16_f32_e32 v5, v6
	v_cvt_f16_f32_e32 v6, v7
	v_cvt_f16_f32_e32 v7, v8
	ds_write_b16 v61, v0 offset:64
	ds_write_b16 v61, v5 offset:72
	ds_write_b16 v61, v6 offset:80
	ds_write_b16 v61, v7 offset:88
	v_cvt_f16_f32_e32 v0, v1
	v_cvt_f16_f32_e32 v1, v2
	v_cvt_f16_f32_e32 v2, v3
	v_cvt_f16_f32_e32 v3, v4
	ds_write_b16 v61, v0 offset:96
	ds_write_b16 v61, v1 offset:104
	ds_write_b16 v61, v2 offset:112
	ds_write_b16 v61, v3 offset:120
	v_add_u32_e32 v0, 48, v53
	v_mul_lo_u32 v0, s2, v0
	s_mov_b64 s[0:1], 0
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
.LBB0_17:                               ; =>This Inner Loop Header: Depth=1
	v_ashrrev_i32_e32 v1, 31, v0
	v_and_b32_e32 v8, 0xf8, v67
	v_lshlrev_b64 v[6:7], 1, v[0:1]
	v_add_co_u32_e32 v51, vcc, 0x200, v51
	v_or_b32_e32 v8, s3, v8
	v_mov_b32_e32 v10, s9
	ds_read_b128 v[2:5], v52
	v_ashrrev_i32_e32 v9, 31, v8
	s_xor_b64 s[6:7], vcc, -1
	v_add_co_u32_e32 v1, vcc, s8, v6
	v_addc_co_u32_e32 v10, vcc, v10, v7, vcc
	v_lshlrev_b64 v[6:7], 1, v[8:9]
	s_and_b64 s[6:7], exec, s[6:7]
	v_add_co_u32_e32 v6, vcc, v1, v6
	v_add_u32_e32 v52, 0x2000, v52
	v_add_u32_e32 v67, 0x1000, v67
	v_add_u32_e32 v0, s4, v0
	s_or_b64 s[0:1], s[6:7], s[0:1]
	v_addc_co_u32_e32 v7, vcc, v10, v7, vcc
	s_waitcnt lgkmcnt(0)
	global_store_dwordx4 v[6:7], v[2:5], off
	s_andn2_b64 exec, exec, s[0:1]
	s_cbranch_execnz .LBB0_17
; %bb.18:
	s_endpgm
	.section	.rodata,#alloc
	.p2align	6, 0x0
	.amdhsa_kernel _Z21mmac_2048_base_kernelPK6__halfS1_PS_iii
		.amdhsa_group_segment_fixed_size 25600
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
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 121
		.amdhsa_next_free_sgpr 15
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
	.size	_Z21mmac_2048_base_kernelPK6__halfS1_PS_iii, .Lfunc_end0-_Z21mmac_2048_base_kernelPK6__halfS1_PS_iii
                                        ; -- End function
	.section	.AMDGPU.csdata
; Kernel info:
; codeLenInByte = 3504
; NumSgprs: 19
; NumVgprs: 121
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 25600 bytes/workgroup (compile time only)
; SGPRBlocks: 2
; VGPRBlocks: 30
; NumSGPRsForWavesPerEU: 19
; NumVGPRsForWavesPerEU: 121
; Occupancy: 2
; WaveLimiterHint : 1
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
    .group_segment_fixed_size: 25600
    .kernarg_segment_align: 8
    .kernarg_segment_size: 36
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 512
    .name:           _Z21mmac_2048_base_kernelPK6__halfS1_PS_iii
    .private_segment_fixed_size: 0
    .sgpr_count:     19
    .sgpr_spill_count: 0
    .symbol:         _Z21mmac_2048_base_kernelPK6__halfS1_PS_iii.kd
    .vgpr_count:     121
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   'amdgcn-amd-amdhsa--gfx936:sramecc+'
amdhsa.version:
  - 1
  - 1
...

	.end_amdgpu_metadata
