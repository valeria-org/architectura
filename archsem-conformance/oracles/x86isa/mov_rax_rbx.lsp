; Deterministic ACL2/x86isa app-view witness for one x86-64 instruction.
; Input: RIP=0x1000, RAX=0x1111, RBX=0x2222, RFLAGS=2,
;        memory[0x1000..0x1002] = 48 89 d8 (MOV RAX, RBX).
; This is a sidecar: archsem library code never loads or invokes ACL2.

(in-package "ACL2")

(include-book "projects/x86isa/tools/execution/init-state"
              :dir :system
              :ttags :all)
(include-book "std/testing/assert-bang-stobj" :dir :system)

(in-package "X86ISA")

(acl2::assert!-stobj
 (b* ((x86 (!app-view t x86))
      ((mv flg x86)
       (init-x86-state-64
        nil
        #x1000
        (list (cons *rax* #x1111)
              (cons *rbx* #x2222))
        nil
        nil
        nil
        nil nil nil
        2
        (list (cons #x1000 #x48)
              (cons #x1001 #x89)
              (cons #x1002 #xd8))
        x86))
      ((when flg)
       (cw "ARCHSEM-X86ISA-INIT-ERROR ~x0~%" flg)
       (mv nil x86))
      (x86 (x86-run 1 x86))
      (result
       (list (cons :rax (rgfi *rax* x86))
             (cons :rbx (rgfi *rbx* x86))
             (cons :rip (rip x86))
             (cons :rflags (rflags x86))
             (cons :ms (ms x86))
             (cons :fault (fault x86))))
      (- (cw "ARCHSEM-X86ISA-RESULT ~x0~%" result))
      (ok? (equal result
                  (list (cons :rax #x2222)
                        (cons :rbx #x2222)
                        (cons :rip #x1003)
                        (cons :rflags 2)
                        (cons :ms nil)
                        (cons :fault nil)))))
   (mv ok? x86))
 x86)

:q
