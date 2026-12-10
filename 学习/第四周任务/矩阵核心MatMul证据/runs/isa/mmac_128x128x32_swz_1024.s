	.text
	.amdgcn_target "amdgcn-amd-amdhsa--gfx936:sramecc+"
	.protected	gemm_kernel             ; -- Begin function gemm_kernel
	.globl	gemm_kernel
	.p2align	8
	.type	gemm_kernel,@function
gemm_kernel:                            ; @gemm_kernel
; %bb.0:
	v_lshlrev_b32_e32 v1, 8, v0
	v_lshlrev_b32_e32 v3, 3, v0
	s_load_dwordx4 s[8:11], s[4:5], 0x0
	s_load_dwordx2 s[0:1], s[4:5], 0x10
	s_lshl_b32 s4, s7, 17
	v_and_b32_e32 v2, 0xfc00, v1
	v_and_b32_e32 v4, 24, v3
	v_lshrrev_b32_e32 v8, 6, v0
	v_lshrrev_b32_e32 v9, 2, v0
	v_lshrrev_b32_e32 v10, 5, v0
	v_lshrrev_b32_e32 v65, 1, v0
	v_or3_b32 v2, v2, s4, v4
	v_and_b32_e32 v4, 0x7e0, v3
	v_and_b32_e32 v3, 16, v3
	v_lshlrev_b32_e32 v6, 2, v0
	v_add_lshl_u32 v8, v8, v9, 5
	v_add_u32_e32 v10, v10, v65
	v_lshrrev_b32_e32 v66, 4, v0
	v_add_u32_e32 v3, v3, v0
	v_mul_u32_u24_e32 v5, 9, v0
	v_and_b32_e32 v1, 0x800, v1
	v_and_b32_e32 v7, 0x3c0, v6
	v_and_b32_e32 v8, 32, v8
	v_lshlrev_b32_e32 v11, 4, v10
	v_add_lshl_u32 v12, v66, v0, 3
	v_and_b32_e32 v3, 16, v3
	v_and_b32_e32 v5, 8, v5
	v_and_b32_e32 v11, 16, v11
	v_and_b32_e32 v12, 8, v12
	v_or3_b32 v1, v7, v1, v8
	v_or3_b32 v1, v1, v11, v12
	v_lshlrev_b32_e32 v7, 5, v0
	v_lshlrev_b32_e32 v67, 1, v2
	v_or3_b32 v2, v4, v3, v5
	s_add_i32 s7, 0, 0x2000
	v_lshlrev_b32_e32 v8, 3, v10
	v_lshl_add_u32 v68, v2, 1, 0
	v_lshl_add_u32 v69, v1, 1, s7
	v_and_b32_e32 v1, 16, v6
	v_and_b32_e32 v2, 0x9e0, v7
	v_and_b32_e32 v8, 8, v8
	v_and_b32_e32 v9, 4, v9
	v_or_b32_e32 v3, v2, v1
	v_or3_b32 v3, v3, v8, v9
	v_lshl_or_b32 v10, v0, 4, v0
	v_lshl_add_u32 v70, v3, 1, 0
	v_lshlrev_b32_e32 v3, 1, v0
	v_and_b32_e32 v10, 0xb07, v10
	v_and_b32_e32 v3, 32, v3
	v_or_b32_e32 v4, v10, v3
	v_and_b32_e32 v5, 8, v0
	v_or_b32_e32 v6, v4, v5
	v_lshl_add_u32 v71, v6, 1, s7
	v_xor_b32_e32 v6, 8, v5
	v_xor_b32_e32 v3, 32, v3
	v_or_b32_e32 v4, v4, v6
	v_or_b32_e32 v3, v10, v3
	v_xor_b32_e32 v1, 16, v1
	v_lshl_add_u32 v72, v4, 1, s7
	v_or_b32_e32 v4, v3, v5
	v_or_b32_e32 v3, v3, v6
	v_or_b32_e32 v1, v2, v1
	v_lshl_add_u32 v73, v4, 1, s7
	v_lshl_add_u32 v74, v3, 1, s7
	v_or3_b32 v1, v1, v8, v9
	s_lshl_b32 s7, s6, 8
	v_lshl_add_u32 v75, v1, 1, 0
	v_lshl_add_u32 v1, v66, 11, s7
	v_and_b32_e32 v2, 15, v0
	v_lshl_or_b32 v76, v2, 4, v1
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
	v_mov_b32_e32 v33, v1
	v_mov_b32_e32 v34, v1
	v_mov_b32_e32 v35, v1
	v_mov_b32_e32 v36, v1
	v_mov_b32_e32 v37, v1
	v_mov_b32_e32 v38, v1
	v_mov_b32_e32 v39, v1
	v_mov_b32_e32 v40, v1
	v_mov_b32_e32 v41, v1
	v_mov_b32_e32 v42, v1
	v_mov_b32_e32 v43, v1
	v_mov_b32_e32 v44, v1
	v_mov_b32_e32 v45, v1
	v_mov_b32_e32 v46, v1
	v_mov_b32_e32 v47, v1
	v_mov_b32_e32 v48, v1
	v_mov_b32_e32 v49, v1
	v_mov_b32_e32 v50, v1
	v_mov_b32_e32 v51, v1
	v_mov_b32_e32 v52, v1
	v_mov_b32_e32 v53, v1
	v_mov_b32_e32 v54, v1
	v_mov_b32_e32 v55, v1
	v_mov_b32_e32 v56, v1
	v_mov_b32_e32 v57, v1
	v_mov_b32_e32 v58, v1
	v_mov_b32_e32 v59, v1
	v_mov_b32_e32 v60, v1
	v_mov_b32_e32 v61, v1
	v_mov_b32_e32 v62, v1
	v_mov_b32_e32 v63, v1
	v_mov_b32_e32 v64, v1
	v_add_u32_e32 v77, 0x80, v72
	v_add_u32_e32 v78, 0x120, v71
	v_add_u32_e32 v79, 0x1a0, v72
	v_add_u32_e32 v80, 32, v71
	v_add_u32_e32 v81, 0xa0, v72
	v_add_u32_e32 v82, 0x100, v71
	v_add_u32_e32 v83, 0x180, v72
	v_add_u32_e32 v84, 0x80, v74
	v_add_u32_e32 v85, 0x120, v73
	v_add_u32_e32 v86, 0x1a0, v74
	v_add_u32_e32 v87, 32, v73
	v_add_u32_e32 v88, 0xa0, v74
	v_add_u32_e32 v89, 0x100, v73
	v_add_u32_e32 v90, 0x180, v74
.LBB0_1:                                ; =>This Inner Loop Header: Depth=1
	s_mov_b64 s[14:15], s[10:11]
	s_mov_b64 s[12:13], s[8:9]
	v_add_u32_e32 v99, 0x20000, v67
	v_add_u32_e32 v107, s5, v76
	s_mov_b32 s12, s2
	s_mov_b32 s13, s3
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
	buffer_load_dwordx4 v[91:94], v67, s[8:11], 0 offen
	buffer_load_dwordx4 v[95:98], v99, s[8:11], 0 offen
	v_add_u32_e32 v108, 0x8000, v107
	buffer_load_dwordx4 v[99:102], v107, s[12:15], 0 offen
	buffer_load_dwordx4 v[103:106], v108, s[12:15], 0 offen
	s_add_i32 s5, s5, 0x10000
	v_add_u32_e32 v67, 64, v67
	s_cmp_eq_u32 s5, 0x200000
	s_waitcnt vmcnt(3)
	ds_write_b128 v68, v[91:94]
	s_waitcnt vmcnt(2)
	ds_write_b128 v68, v[95:98] offset:4096
	s_waitcnt vmcnt(1)
	ds_write_b128 v69, v[99:102]
	s_waitcnt vmcnt(0)
	ds_write_b128 v69, v[103:106] offset:2048
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_waitcnt lgkmcnt(0)
	ds_read2st64_b64 v[91:94], v70 offset1:2
	ds_read2st64_b64 v[95:98], v70 offset0:4 offset1:6
	ds_read_u16 v103, v71
	ds_read_u16 v104, v71 offset:32
	ds_read_u16 v105, v72 offset:128
	ds_read_u16 v106, v72 offset:160
	ds_read_u16 v115, v77 offset:2048
	ds_read_u16 v116, v78 offset:2048
	ds_read_u16 v117, v79 offset:2048
	ds_read_u16 v118, v71 offset:2048
	ds_read_u16 v107, v71 offset:288
	ds_read_u16 v109, v71 offset:256
	ds_read_u16 v113, v74 offset:160
	ds_read_u16 v111, v74 offset:416
	ds_read_u16 v114, v74 offset:384
	ds_read_u16 v119, v74 offset:128
	ds_read_u16 v108, v72 offset:416
	ds_read_u16 v110, v72 offset:384
	ds_read_u16 v112, v73 offset:288
	ds_read_u16 v120, v73 offset:256
	ds_read2st64_b64 v[99:102], v75 offset1:2
	ds_read_u16 v121, v80 offset:2048
	ds_read_u16 v122, v81 offset:2048
	ds_read_u16 v123, v82 offset:2048
	ds_read_u16 v124, v73 offset:32
	ds_read_u16 v125, v73
	ds_read_u16 v126, v83 offset:2048
	ds_read_u16 v127, v73 offset:2048
	ds_read_u16 v128, v84 offset:2048
	ds_read_u16 v129, v85 offset:2048
	ds_read_u16 v130, v86 offset:2048
	s_waitcnt lgkmcnt(12)
	v_perm_b32 v112, v111, v112, s7
	s_waitcnt lgkmcnt(5)
	v_perm_b32 v111, v119, v125, s7
	ds_read_u16 v125, v87 offset:2048
	ds_read_u16 v131, v88 offset:2048
	v_perm_b32 v113, v113, v124, s7
	ds_read_u16 v124, v89 offset:2048
	ds_read_u16 v132, v90 offset:2048
	v_perm_b32 v108, v108, v107, s7
	v_perm_b32 v107, v105, v103, s7
	v_perm_b32 v110, v110, v109, s7
	v_perm_b32 v109, v106, v104, s7
	ds_read2st64_b64 v[103:106], v75 offset0:4 offset1:6
	v_perm_b32 v114, v114, v120, s7
	v_perm_b32 v116, v117, v116, s7
	v_perm_b32 v115, v115, v118, s7
	s_waitcnt lgkmcnt(9)
	v_perm_b32 v118, v126, v123, s7
	v_perm_b32 v117, v122, v121, s7
	s_waitcnt lgkmcnt(5)
	v_perm_b32 v120, v130, v129, s7
	v_perm_b32 v119, v128, v127, s7
	s_waitcnt lgkmcnt(1)
	v_perm_b32 v122, v132, v124, s7
	v_perm_b32 v121, v131, v125, s7
	v_mmac_f32_16x16x16_f16 v[61:64], v[91:92], v[107:108], v[61:64]
	v_mmac_f32_16x16x16_f16 v[57:60], v[91:92], v[109:110], v[57:60]
	v_mmac_f32_16x16x16_f16 v[53:56], v[91:92], v[111:112], v[53:56]
	v_mmac_f32_16x16x16_f16 v[49:52], v[91:92], v[113:114], v[49:52]
	v_mmac_f32_16x16x16_f16 v[45:48], v[93:94], v[107:108], v[45:48]
	v_mmac_f32_16x16x16_f16 v[41:44], v[93:94], v[109:110], v[41:44]
	v_mmac_f32_16x16x16_f16 v[37:40], v[93:94], v[111:112], v[37:40]
	v_mmac_f32_16x16x16_f16 v[33:36], v[93:94], v[113:114], v[33:36]
	v_mmac_f32_16x16x16_f16 v[29:32], v[95:96], v[107:108], v[29:32]
	v_mmac_f32_16x16x16_f16 v[25:28], v[95:96], v[109:110], v[25:28]
	v_mmac_f32_16x16x16_f16 v[21:24], v[95:96], v[111:112], v[21:24]
	v_mmac_f32_16x16x16_f16 v[17:20], v[95:96], v[113:114], v[17:20]
	v_mmac_f32_16x16x16_f16 v[13:16], v[97:98], v[107:108], v[13:16]
	v_mmac_f32_16x16x16_f16 v[9:12], v[97:98], v[109:110], v[9:12]
	v_mmac_f32_16x16x16_f16 v[5:8], v[97:98], v[111:112], v[5:8]
	v_mmac_f32_16x16x16_f16 v[1:4], v[97:98], v[113:114], v[1:4]
	v_mmac_f32_16x16x16_f16 v[61:64], v[99:100], v[115:116], v[61:64]
	v_mmac_f32_16x16x16_f16 v[57:60], v[99:100], v[117:118], v[57:60]
	v_mmac_f32_16x16x16_f16 v[53:56], v[99:100], v[119:120], v[53:56]
	v_mmac_f32_16x16x16_f16 v[49:52], v[99:100], v[121:122], v[49:52]
	v_mmac_f32_16x16x16_f16 v[45:48], v[101:102], v[115:116], v[45:48]
	v_mmac_f32_16x16x16_f16 v[41:44], v[101:102], v[117:118], v[41:44]
	v_mmac_f32_16x16x16_f16 v[37:40], v[101:102], v[119:120], v[37:40]
	v_mmac_f32_16x16x16_f16 v[33:36], v[101:102], v[121:122], v[33:36]
	s_waitcnt lgkmcnt(0)
	v_mmac_f32_16x16x16_f16 v[29:32], v[103:104], v[115:116], v[29:32]
	v_mmac_f32_16x16x16_f16 v[25:28], v[103:104], v[117:118], v[25:28]
	v_mmac_f32_16x16x16_f16 v[21:24], v[103:104], v[119:120], v[21:24]
	v_mmac_f32_16x16x16_f16 v[17:20], v[103:104], v[121:122], v[17:20]
	v_mmac_f32_16x16x16_f16 v[13:16], v[105:106], v[115:116], v[13:16]
	v_mmac_f32_16x16x16_f16 v[9:12], v[105:106], v[117:118], v[9:12]
	v_mmac_f32_16x16x16_f16 v[5:8], v[105:106], v[119:120], v[5:8]
	v_mmac_f32_16x16x16_f16 v[1:4], v[105:106], v[121:122], v[1:4]
	s_cbranch_scc0 .LBB0_1
; %bb.2:
	s_lshl_b32 s2, s6, 7
	v_lshlrev_b32_e32 v0, 10, v0
	v_and_b32_e32 v67, 0x10000, v0
	s_add_i32 s2, s2, s4
	v_and_b32_e32 v0, 0x3c00, v0
	v_and_b32_e32 v65, 64, v65
	v_add_u32_e32 v67, s2, v67
	v_cvt_f16_f32_e32 v61, v61
	v_add3_u32 v0, v67, v0, v65
	v_cvt_f16_f32_e32 v62, v62
	v_and_or_b32 v0, v66, 3, v0
	s_mov_b32 s3, 0x20000
	s_mov_b32 s2, -1
	v_lshlrev_b32_e32 v0, 1, v0
	buffer_store_short v61, v0, s[0:3], 0 offen
	v_or_b32_e32 v61, 8, v0
	v_cvt_f16_f32_e32 v63, v63
	buffer_store_short v62, v61, s[0:3], 0 offen
	v_cvt_f16_f32_e32 v62, v64
	v_cvt_f16_f32_e32 v57, v57
	v_or_b32_e32 v61, 16, v0
	v_cvt_f16_f32_e32 v58, v58
	buffer_store_short v63, v61, s[0:3], 0 offen
	v_or_b32_e32 v61, 24, v0
	buffer_store_short v62, v61, s[0:3], 0 offen
	v_or_b32_e32 v61, 32, v0
	buffer_store_short v57, v61, s[0:3], 0 offen
	v_or_b32_e32 v57, 40, v0
	v_cvt_f16_f32_e32 v59, v59
	buffer_store_short v58, v57, s[0:3], 0 offen
	v_cvt_f16_f32_e32 v58, v60
	v_cvt_f16_f32_e32 v53, v53
	v_or_b32_e32 v57, 48, v0
	v_cvt_f16_f32_e32 v54, v54
	buffer_store_short v59, v57, s[0:3], 0 offen
	v_or_b32_e32 v57, 56, v0
	buffer_store_short v58, v57, s[0:3], 0 offen
	v_or_b32_e32 v57, 64, v0
	buffer_store_short v53, v57, s[0:3], 0 offen
	v_or_b32_e32 v53, 0x48, v0
	v_cvt_f16_f32_e32 v55, v55
	buffer_store_short v54, v53, s[0:3], 0 offen
	v_cvt_f16_f32_e32 v54, v56
	v_cvt_f16_f32_e32 v49, v49
	v_or_b32_e32 v53, 0x50, v0
	v_cvt_f16_f32_e32 v50, v50
	buffer_store_short v55, v53, s[0:3], 0 offen
	v_or_b32_e32 v53, 0x58, v0
	buffer_store_short v54, v53, s[0:3], 0 offen
	v_or_b32_e32 v53, 0x60, v0
	buffer_store_short v49, v53, s[0:3], 0 offen
	v_or_b32_e32 v49, 0x68, v0
	v_cvt_f16_f32_e32 v51, v51
	buffer_store_short v50, v49, s[0:3], 0 offen
	v_cvt_f16_f32_e32 v49, v52
	v_cvt_f16_f32_e32 v45, v45
	v_cvt_f16_f32_e32 v41, v41
	v_cvt_f16_f32_e32 v37, v37
	v_cvt_f16_f32_e32 v33, v33
	v_or_b32_e32 v50, 0x70, v0
	v_cvt_f16_f32_e32 v46, v46
	v_cvt_f16_f32_e32 v42, v42
	v_cvt_f16_f32_e32 v38, v38
	v_cvt_f16_f32_e32 v34, v34
	v_cvt_f16_f32_e32 v29, v29
	v_cvt_f16_f32_e32 v25, v25
	v_cvt_f16_f32_e32 v21, v21
	v_cvt_f16_f32_e32 v17, v17
	v_cvt_f16_f32_e32 v13, v13
	v_cvt_f16_f32_e32 v9, v9
	v_cvt_f16_f32_e32 v5, v5
	v_cvt_f16_f32_e32 v1, v1
	buffer_store_short v51, v50, s[0:3], 0 offen
	v_or_b32_e32 v50, 0x78, v0
	v_cvt_f16_f32_e32 v47, v47
	v_cvt_f16_f32_e32 v43, v43
	v_cvt_f16_f32_e32 v39, v39
	v_cvt_f16_f32_e32 v35, v35
	v_cvt_f16_f32_e32 v30, v30
	v_cvt_f16_f32_e32 v26, v26
	v_cvt_f16_f32_e32 v22, v22
	v_cvt_f16_f32_e32 v18, v18
	v_cvt_f16_f32_e32 v14, v14
	v_cvt_f16_f32_e32 v10, v10
	v_cvt_f16_f32_e32 v6, v6
	v_cvt_f16_f32_e32 v2, v2
	buffer_store_short v49, v50, s[0:3], 0 offen
	v_add_u32_e32 v49, 0x8000, v0
	v_cvt_f16_f32_e32 v48, v48
	v_cvt_f16_f32_e32 v44, v44
	v_cvt_f16_f32_e32 v40, v40
	v_cvt_f16_f32_e32 v36, v36
	v_cvt_f16_f32_e32 v31, v31
	v_cvt_f16_f32_e32 v27, v27
	v_cvt_f16_f32_e32 v23, v23
	v_cvt_f16_f32_e32 v19, v19
	v_cvt_f16_f32_e32 v15, v15
	v_cvt_f16_f32_e32 v11, v11
	v_cvt_f16_f32_e32 v7, v7
	v_cvt_f16_f32_e32 v3, v3
	buffer_store_short v45, v49, s[0:3], 0 offen
	buffer_store_short v46, v49, s[0:3], 0 offen offset:8
	buffer_store_short v47, v49, s[0:3], 0 offen offset:16
	buffer_store_short v48, v49, s[0:3], 0 offen offset:24
	buffer_store_short v41, v49, s[0:3], 0 offen offset:32
	buffer_store_short v42, v49, s[0:3], 0 offen offset:40
	buffer_store_short v43, v49, s[0:3], 0 offen offset:48
	buffer_store_short v44, v49, s[0:3], 0 offen offset:56
	buffer_store_short v37, v49, s[0:3], 0 offen offset:64
	buffer_store_short v38, v49, s[0:3], 0 offen offset:72
	buffer_store_short v39, v49, s[0:3], 0 offen offset:80
	buffer_store_short v40, v49, s[0:3], 0 offen offset:88
	buffer_store_short v33, v49, s[0:3], 0 offen offset:96
	buffer_store_short v34, v49, s[0:3], 0 offen offset:104
	buffer_store_short v35, v49, s[0:3], 0 offen offset:112
	buffer_store_short v36, v49, s[0:3], 0 offen offset:120
	v_add_u32_e32 v33, 0x10000, v0
	v_cvt_f16_f32_e32 v32, v32
	v_cvt_f16_f32_e32 v28, v28
	v_cvt_f16_f32_e32 v24, v24
	v_cvt_f16_f32_e32 v20, v20
	v_add_u32_e32 v0, 0x18000, v0
	v_cvt_f16_f32_e32 v16, v16
	v_cvt_f16_f32_e32 v12, v12
	v_cvt_f16_f32_e32 v8, v8
	v_cvt_f16_f32_e32 v4, v4
	buffer_store_short v29, v33, s[0:3], 0 offen
	buffer_store_short v30, v33, s[0:3], 0 offen offset:8
	buffer_store_short v31, v33, s[0:3], 0 offen offset:16
	buffer_store_short v32, v33, s[0:3], 0 offen offset:24
	buffer_store_short v25, v33, s[0:3], 0 offen offset:32
	buffer_store_short v26, v33, s[0:3], 0 offen offset:40
	buffer_store_short v27, v33, s[0:3], 0 offen offset:48
	buffer_store_short v28, v33, s[0:3], 0 offen offset:56
	buffer_store_short v21, v33, s[0:3], 0 offen offset:64
	buffer_store_short v22, v33, s[0:3], 0 offen offset:72
	buffer_store_short v23, v33, s[0:3], 0 offen offset:80
	buffer_store_short v24, v33, s[0:3], 0 offen offset:88
	buffer_store_short v17, v33, s[0:3], 0 offen offset:96
	buffer_store_short v18, v33, s[0:3], 0 offen offset:104
	buffer_store_short v19, v33, s[0:3], 0 offen offset:112
	buffer_store_short v20, v33, s[0:3], 0 offen offset:120
	buffer_store_short v13, v0, s[0:3], 0 offen
	buffer_store_short v14, v0, s[0:3], 0 offen offset:8
	buffer_store_short v15, v0, s[0:3], 0 offen offset:16
	buffer_store_short v16, v0, s[0:3], 0 offen offset:24
	buffer_store_short v9, v0, s[0:3], 0 offen offset:32
	buffer_store_short v10, v0, s[0:3], 0 offen offset:40
	buffer_store_short v11, v0, s[0:3], 0 offen offset:48
	buffer_store_short v12, v0, s[0:3], 0 offen offset:56
	buffer_store_short v5, v0, s[0:3], 0 offen offset:64
	buffer_store_short v6, v0, s[0:3], 0 offen offset:72
	buffer_store_short v7, v0, s[0:3], 0 offen offset:80
	buffer_store_short v8, v0, s[0:3], 0 offen offset:88
	buffer_store_short v1, v0, s[0:3], 0 offen offset:96
	buffer_store_short v2, v0, s[0:3], 0 offen offset:104
	buffer_store_short v3, v0, s[0:3], 0 offen offset:112
	buffer_store_short v4, v0, s[0:3], 0 offen offset:120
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
		.amdhsa_next_free_vgpr 133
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
; codeLenInByte = 2596
; NumSgprs: 20
; NumVgprs: 133
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 2
; VGPRBlocks: 33
; NumSGPRsForWavesPerEU: 20
; NumVGPRsForWavesPerEU: 133
; Occupancy: 1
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
    .max_flat_workgroup_size: 256
    .name:           gemm_kernel
    .private_segment_fixed_size: 0
    .sgpr_count:     20
    .sgpr_spill_count: 0
    .symbol:         gemm_kernel.kd
    .vgpr_count:     133
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   'amdgcn-amd-amdhsa--gfx936:sramecc+'
amdhsa.version:
  - 1
  - 1
...

	.end_amdgpu_metadata
