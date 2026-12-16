.intel_syntax noprefix
.text
# One entry point per weight width. Argument: pointer to a block of 8-byte fields
#   0 packed   8 rowBytes  16 norms  24 groups  32 stride  40 weightedScales  48 offsets
#  56 values  64 scaled   72 tables  80 y       88 count   96 prefetchDistance
# 104 cols   112 ldy (both read by the pair kernels only)
# The first instruction (mov rax, rdi | mov rax, rcx) is patched per ABI at load time.
# Only ymm0-5 and ymm16-31 are written, so the Win64 callee-saved xmm6-15 stay intact.

.macro CORR acc, k
    vxorps \acc, \acc, \acc
    mov rdi, r10
.rept \k
    add rdi, r11
.endr
    mov rsi, rbx
.rept \k
    add rsi, r15
.endr
    mov rdx, [rax+40]
    mov r13, [rax+48]
    xor ecx, ecx
1:
    vpmovzxwd ymm4, [rdi + rcx*2]
    vpslld ymm4, ymm4, 13
    vmulps ymm4, ymm4, [rdx + rcx*4]
    vmovups [rsi + rcx*4], ymm4
    vfnmadd231ps \acc, ymm4, [r13 + rcx*4]
    add rcx, 8
    cmp rcx, [rax+32]
    jb 1b
.endm

.macro DOT acc
    vpxord ymm26, ymm26, ymm26
    vpxord ymm27, ymm27, ymm27
    vpdpbusd ymm26, ymm22, ymm18
    vpdpbusd ymm27, ymm23, ymm19
    vpdpbusd ymm26, ymm24, ymm20
    vpdpbusd ymm27, ymm25, ymm21
    vpaddd ymm26, ymm26, ymm27
    vcvtdq2ps ymm26, ymm26
    vbroadcastss ymm28, [r13 + rdx*4]
    vfmadd231ps \acc, ymm26, ymm28
.endm

.macro EXPAND bits, addr, addrhi
.if \bits == 2
    vmovdqu64 ymm22, \addr
    vpsrlw ymm24, ymm22, 4
    vpermb ymm23, ymm22, ymm17
    vpermb ymm22, ymm22, ymm16
    vpermb ymm25, ymm24, ymm17
    vpermb ymm24, ymm24, ymm16
.else
    vmovdqu64 ymm22, \addr
    vmovdqu64 ymm24, \addrhi
    vpsrlw ymm23, ymm22, 4
    vpsrlw ymm25, ymm24, 4
    vpermb ymm22, ymm22, ymm16
    vpermb ymm23, ymm23, ymm16
    vpermb ymm24, ymm24, ymm16
    vpermb ymm25, ymm25, ymm16
.endif
.endm

.macro KERNEL bits, gbytes
    mov rax, rdi
    push rbx
    push rbp
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    mov r8,  [rax]
    mov r9,  [rax+8]
    lea r12, [r9+r9*2]
    mov r10, [rax+16]
    mov r11, [rax+24]
    add r11, r11
    mov r15, [rax+32]
    shl r15, 2
    mov rbx, [rax+64]
    mov rbp, [rax+96]
    mov rcx, [rax+72]
    vmovdqu64 ymm16, [rcx]
    vmovdqu64 ymm17, [rcx+32]
    cmp qword ptr [rax+88], 0
    je 9f
2:
    CORR ymm0, 0
    CORR ymm1, 1
    CORR ymm2, 2
    CORR ymm3, 3
    xor edx, edx
    xor ecx, ecx
    mov rsi, [rax+56]
3:
    test ecx, 63
    jnz 4f
    lea rdi, [r8 + rcx]
    add rdi, rbp
    prefetcht0 [rdi]
    prefetcht0 [rdi + r9]
    prefetcht0 [rdi + r9*2]
    prefetcht0 [rdi + r12]
4:
    vmovdqu64 ymm18, [rsi]
    vmovdqu64 ymm19, [rsi+32]
    vmovdqu64 ymm20, [rsi+64]
    vmovdqu64 ymm21, [rsi+96]
    lea rdi, [r8 + rcx]
    mov r13, rbx
    EXPAND \bits, "[rdi]", "[rdi+32]"
    DOT ymm0
    add r13, r15
    EXPAND \bits, "[rdi+r9]", "[rdi+r9+32]"
    DOT ymm1
    add r13, r15
    EXPAND \bits, "[rdi+r9*2]", "[rdi+r9*2+32]"
    DOT ymm2
    add r13, r15
    EXPAND \bits, "[rdi+r12]", "[rdi+r12+32]"
    DOT ymm3
    add rcx, \gbytes
    add rsi, 128
    inc rdx
    cmp rdx, [rax+24]
    jb 3b
    vhaddps ymm4, ymm0, ymm1
    vhaddps ymm5, ymm2, ymm3
    vhaddps ymm4, ymm4, ymm5
    vextractf128 xmm5, ymm4, 1
    vaddps xmm4, xmm4, xmm5
    mov rcx, [rax+80]
    vmovups [rcx], xmm4
    add rcx, 16
    mov [rax+80], rcx
    lea r8, [r8 + r9*4]
    lea r10, [r10 + r11*4]
    dec qword ptr [rax+88]
    jnz 2b
9:
    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbp
    pop rbx
    ret
.endm

.globl block2
block2:
    KERNEL 2, 32
.balign 64, 0xcc
.globl block4
block4:
    KERNEL 4, 64
.balign 64, 0xcc

# Two rows x four tokens (Gemv.Pair4), for prefill tiles. Extra fields: 104 cols, 112 ldy (floats).
# scaled holds eight rows of stride floats: (row r, token t) at (4r + t) * stride.
# GPRs: r8 packed pair base, r9 rowBytes, r10 norms pair base, r11 norm row bytes, rbx scaled,
# rbp prefetch distance, r12 cols (3 * stride bytes during corrections), r13 3 * cols,
# r15 stride bytes, rcx/rdx/rsi/rdi/r14 scratch.

.macro PCORR tokens
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vpxord ymm28, ymm28, ymm28
    vpxord ymm29, ymm29, ymm29
.if \tokens == 4
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
    vpxord ymm30, ymm30, ymm30
    vpxord ymm31, ymm31, ymm31
    lea r12, [r15 + r15*2]
.endif
    mov r13, r10
    mov rsi, [rax+40]
    mov rdi, [rax+48]
    mov r14, rbx
    lea rdx, [rbx + r15*\tokens]
    xor ecx, ecx
1:
    vpmovzxwd ymm18, [r13]
    vpslld ymm18, ymm18, 13
    vpmovzxwd ymm19, [r13 + r11]
    vpslld ymm19, ymm19, 13
    PCORR1 0, ymm0, ymm28, "[rsi]", "[rdi]", "[r14]", "[rdx]"
    PCORR1 1, ymm1, ymm29, "[rsi + r15]", "[rdi + r15]", "[r14 + r15]", "[rdx + r15]"
.if \tokens == 4
    PCORR1 2, ymm2, ymm30, "[rsi + r15*2]", "[rdi + r15*2]", "[r14 + r15*2]", "[rdx + r15*2]"
    PCORR1 3, ymm3, ymm31, "[rsi + r12]", "[rdi + r12]", "[r14 + r12]", "[rdx + r12]"
.endif
    add r13, 16
    add rsi, 32
    add rdi, 32
    add r14, 32
    add rdx, 32
    add rcx, 8
    cmp rcx, [rax+32]
    jb 1b
.endm

.macro PCORR1 t, acc0, acc1, ws, off, s0, s1
    vmulps ymm20, ymm18, \ws
    vmovups \s0, ymm20
    vfnmadd231ps \acc0, ymm20, \off
    vmulps ymm21, ymm19, \ws
    vmovups \s1, ymm21
    vfnmadd231ps \acc1, ymm21, \off
.endm

# PDOT acc, x, xhi-offsets via memory operands, scale address
.macro PDOT acc, x0, x1, x2, x3, scale
    vpxord ymm22, ymm22, ymm22
    vpxord ymm23, ymm23, ymm23
    vpdpbusd ymm22, ymm18, \x0
    vpdpbusd ymm23, ymm19, \x1
    vpdpbusd ymm22, ymm20, \x2
    vpdpbusd ymm23, ymm21, \x3
    vpaddd ymm22, ymm22, ymm23
    vcvtdq2ps ymm22, ymm22
    vbroadcastss ymm24, \scale
    vfmadd231ps \acc, ymm22, ymm24
.endm

.macro PEXPAND bits, addr, addrhi
.if \bits == 2
    vmovdqu64 ymm18, \addr
    vpsrlw ymm20, ymm18, 4
    vpermb ymm19, ymm18, ymm17
    vpermb ymm18, ymm18, ymm16
    vpermb ymm21, ymm20, ymm17
    vpermb ymm20, ymm20, ymm16
.else
    vmovdqu64 ymm18, \addr
    vmovdqu64 ymm20, \addrhi
    vpsrlw ymm19, ymm18, 4
    vpsrlw ymm21, ymm20, 4
    vpermb ymm18, ymm18, ymm16
    vpermb ymm19, ymm19, ymm16
    vpermb ymm20, ymm20, ymm16
    vpermb ymm21, ymm21, ymm16
.endif
.endm

.macro PTOKENS tokens, a0, a1, a2, a3
    PDOT \a0, "[rsi]", "[rsi+32]", "[rsi+64]", "[rsi+96]", "[r14]"
    PDOT \a1, "[rsi+r12]", "[rsi+r12+32]", "[rsi+r12+64]", "[rsi+r12+96]", "[r14+r15]"
.if \tokens == 4
    PDOT \a2, "[rsi+r12*2]", "[rsi+r12*2+32]", "[rsi+r12*2+64]", "[rsi+r12*2+96]", "[r14+r15*2]"
    PDOT \a3, "[rsi+r13]", "[rsi+r13+32]", "[rsi+r13+64]", "[rsi+r13+96]", "[rdi+r15]"
.endif
.endm

# Store lanes of xmm4 to y[0], y[ldy], y[2 ldy], y[3 ldy] with y in rcx and ldy bytes in rdx.
.macro PSTORE tokens
    vhaddps ymm4, ymm0, ymm1
.if \tokens == 4
    vhaddps ymm5, ymm2, ymm3
    vhaddps ymm4, ymm4, ymm5
.else
    vhaddps ymm4, ymm4, ymm4
.endif
    vextractf128 xmm5, ymm4, 1
    vaddps xmm4, xmm4, xmm5
    vmovss [rcx], xmm4
    vextractps [rcx + rdx], xmm4, 1
.if \tokens == 4
    vextractps [rcx + rdx*2], xmm4, 2
    lea rsi, [rcx + rdx*2]
    vextractps [rsi + rdx], xmm4, 3
.endif
.endm

.macro PAIR bits, gbytes, tokens
    mov rax, rdi
    push rbx
    push rbp
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    mov r8,  [rax]
    mov r9,  [rax+8]
    mov r10, [rax+16]
    mov r11, [rax+24]
    add r11, r11
    mov r15, [rax+32]
    shl r15, 2
    mov rbx, [rax+64]
    mov rbp, [rax+96]
    mov rcx, [rax+72]
    vmovdqu64 ymm16, [rcx]
    vmovdqu64 ymm17, [rcx+32]
    cmp qword ptr [rax+88], 0
    je 9f
2:
    PCORR \tokens
    mov r12, [rax+104]
.if \tokens == 4
    lea r13, [r12 + r12*2]
.endif
    xor edx, edx
    xor ecx, ecx
    mov rsi, [rax+56]
3:
    test ecx, 63
    jnz 4f
    lea rdi, [r8 + rcx]
    add rdi, rbp
    prefetcht0 [rdi]
    prefetcht0 [rdi + r9]
4:
    lea r14, [rbx + rdx*4]
    lea rdi, [r14 + r15*2]
    PEXPAND \bits, "[r8 + rcx]", "[r8 + rcx + 32]"
    PTOKENS \tokens, ymm0, ymm1, ymm2, ymm3
    lea r14, [r14 + r15*\tokens]
    lea rdi, [r8 + rcx]
    PEXPAND \bits, "[rdi + r9]", "[rdi + r9 + 32]"
    lea rdi, [r14 + r15*2]
    PTOKENS \tokens, ymm28, ymm29, ymm30, ymm31
    add rcx, \gbytes
    add rsi, 128
    inc rdx
    cmp rdx, [rax+24]
    jb 3b
    mov rcx, [rax+80]
    mov rdx, [rax+112]
    shl rdx, 2
    PSTORE \tokens
    vmovaps ymm0, ymm28
    vmovaps ymm1, ymm29
.if \tokens == 4
    vmovaps ymm2, ymm30
    vmovaps ymm3, ymm31
.endif
    add rcx, 4
    PSTORE \tokens
    add rcx, 4
    mov [rax+80], rcx
    lea r8, [r8 + r9*2]
    lea r10, [r10 + r11*2]
    dec qword ptr [rax+88]
    jnz 2b
9:
    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbp
    pop rbx
    ret
.endm

.globl pair2
pair2:
    PAIR 2, 32, 4
.balign 64, 0xcc
.globl pair4
pair4:
    PAIR 4, 64, 4
.balign 64, 0xcc
.globl pairTwoTokens2
pairTwoTokens2:
    PAIR 2, 32, 2
.balign 64, 0xcc
.globl pairTwoTokens4
pairTwoTokens4:
    PAIR 4, 64, 2
.balign 64, 0xcc

.macro QUERY8 q, off
    kmovw k1, r10d
    vpxord \q, \q, \q
    vpgatherqq \q{k1}, [r8 + zmm1*8 + \off]
    vpdpbusd zmm23, zmm22, \q
.endm

.macro DOT8 q, off, rows
    vpbroadcastq zmm28, [r8 + \off]
    vpxord zmm28, zmm28, zmm22
    vpdpbusd zmm24, zmm28, \q
.if \rows == 4
    vpbroadcastq zmm29, [r8 + r9 + \off]
    vpbroadcastq zmm30, [r8 + r9*2 + \off]
    vpbroadcastq zmm31, [r8 + r10 + \off]
    vpxord zmm29, zmm29, zmm22
    vpxord zmm30, zmm30, zmm22
    vpxord zmm31, zmm31, zmm22
    vpdpbusd zmm25, zmm29, \q
    vpdpbusd zmm26, zmm30, \q
    vpdpbusd zmm27, zmm31, \q
.endif
.endm

.macro SCORE6 rows
    vmovdqa64 zmm24, zmm23
.if \rows == 4
    vmovdqa64 zmm25, zmm23
    vmovdqa64 zmm26, zmm23
    vmovdqa64 zmm27, zmm23
.endif
    DOT8 zmm16,  0, \rows
    DOT8 zmm17,  8, \rows
    DOT8 zmm18, 16, \rows
    DOT8 zmm19, 24, \rows
    DOT8 zmm20, 32, \rows
    DOT8 zmm21, 40, \rows
.endm

.macro WRITE6 z, y, off
    vpsrlq zmm28, \z, 32
    vpaddd \z, \z, zmm28
    vpmovqd \y, \z
    vcvtdq2ps \y, \y
    vmulps \y, \y, dword ptr [rdx]{1to8}
    vmulps \y, \y, ymm4
    vmovups [r11 + \off], \y
    add rdx, r10
.endm

.balign 64, 0xcc
.LheadOffsets:
    .quad 0, 6, 12, 18, 24, 30, 0, 0
.globl scores6
scores6:
    mov rax, rdi
    mov r8, [rax]
    vmovdqu64 zmm1, [rip + .LheadOffsets]
    mov r10d, 0x80808080
    vpbroadcastd zmm22, r10d
    mov r10d, 0x3f
    vpxord zmm23, zmm23, zmm23
    QUERY8 zmm16,  0
    QUERY8 zmm17,  8
    QUERY8 zmm18, 16
    QUERY8 zmm19, 24
    QUERY8 zmm20, 32
    QUERY8 zmm21, 40
    vpxord zmm0, zmm0, zmm0
    vpsubd zmm23, zmm0, zmm23
    mov r8, [rax+8]
    mov rdx, [rax+16]
    mov r10, [rax+24]
    vmovups ymm4, [r10]
    mov r11, [rax+32]
    mov rcx, [rax+40]
    mov r9, [rax+48]
    cmp rcx, 4
    jb 2f
1:
    lea r10, [r9+r9*2]
    SCORE6 4
    mov r10, [rax+56]
    WRITE6 zmm24, ymm24, 0
    WRITE6 zmm25, ymm25, 32
    WRITE6 zmm26, ymm26, 64
    WRITE6 zmm27, ymm27, 96
    lea r8, [r8+r9*4]
    add r11, 128
    sub rcx, 4
    cmp rcx, 4
    jae 1b
2:
    test rcx, rcx
    jz 5f
    mov r10, [rax+56]
    mov eax, 4
3:
    SCORE6 1
    WRITE6 zmm24, ymm24, 0
    add r8, r9
    add r11, 32
    dec eax
    dec rcx
    jnz 3b
4:
    vmovups [r11], ymm24
    add r11, 32
    dec eax
    jnz 4b
5:
    vzeroupper
    ret
