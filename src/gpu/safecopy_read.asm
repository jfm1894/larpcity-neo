; safecopy.rs's routine (gpu-mods-a-2): copies `len` (r8) bytes from `src` (rdx) to `dst` (rcx) with one
; `rep movsb`; 0 if done, 1 if a page faulted (the vectored handler of safecopy_win.cpp moves a thread that faulted
; at larp_cpp_read_in_place_at to larp_cpp_read_in_place_fault). Named apart from the Rust layer's own copy of it,
; which links beside it.
PUBLIC larp_cpp_read_in_place
PUBLIC larp_cpp_read_in_place_at
PUBLIC larp_cpp_read_in_place_fault

.code

ALIGN 16
larp_cpp_read_in_place PROC FRAME
  push rdi
  .pushreg rdi
  push rsi
  .pushreg rsi
  .endprolog
  mov rdi, rcx
  mov rsi, rdx
  mov rcx, r8
larp_cpp_read_in_place_at::
  rep movsb
  xor eax, eax
  pop rsi
  pop rdi
  ret
larp_cpp_read_in_place_fault::
  mov eax, 1
  pop rsi
  pop rdi
  ret
larp_cpp_read_in_place ENDP

END
