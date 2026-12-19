#!/usr/bin/python3 -I
"""Landlock filesystem sandbox (Linux >= 5.13, unprivileged); also scopes signals/abstract sockets (ABI >= 6), seccomp refuses path-based chmod/chown/xattr/utime.
    landlock_exec.py --ro PATH ... --rw PATH ... --rwn PATH ... -- CMD ARGS...   (--ro read+exec, --rw full, --rwn read/write without exec)"""
import ctypes, os, sys

SYS_CREATE, SYS_ADD_RULE, SYS_RESTRICT = 444, 445, 446          # x86_64
PR_SET_NO_NEW_PRIVS = 38
RULE_PATH_BENEATH = 1
F = dict(EXECUTE=1 << 0, WRITE_FILE=1 << 1, READ_FILE=1 << 2, READ_DIR=1 << 3, REMOVE_DIR=1 << 4, REMOVE_FILE=1 << 5,
         MAKE_CHAR=1 << 6, MAKE_DIR=1 << 7, MAKE_REG=1 << 8, MAKE_SOCK=1 << 9, MAKE_FIFO=1 << 10, MAKE_BLOCK=1 << 11,
         MAKE_SYM=1 << 12, REFER=1 << 13, TRUNCATE=1 << 14, IOCTL_DEV=1 << 15)
FILE_ONLY = F["EXECUTE"] | F["WRITE_FILE"] | F["READ_FILE"] | F["TRUNCATE"] | F["IOCTL_DEV"]
SCOPE_ABSTRACT_UNIX, SCOPE_SIGNAL = 1, 2


class RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64), ("scoped", ctypes.c_uint64)]


class PathBeneath(ctypes.Structure):
    _pack_ = 1
    _layout_ = "ms"
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


# seccomp: Landlock does not cover metadata changes; fd-based variants stay allowed (Landlock already decides what can be opened).
DENY_PATH_SYSCALLS = {90: "chmod", 268: "fchmodat", 452: "fchmodat2", 92: "chown", 94: "lchown", 260: "fchownat",
                      188: "setxattr", 189: "lsetxattr", 197: "removexattr", 198: "lremovexattr", 463: "setxattrat",
                      466: "removexattrat", 132: "utime", 235: "utimes", 261: "futimesat"}
NR_UTIMENSAT = 280                 # denied only when a pathname is given (args[1] != NULL)
AUDIT_ARCH_X86_64 = 0xC000003E


class SockFilter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint16), ("jt", ctypes.c_uint8), ("jf", ctypes.c_uint8), ("k", ctypes.c_uint32)]


class SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_uint16), ("filter", ctypes.POINTER(SockFilter))]


def seccomp_program():
    LD, JEQ, JGE, RET = 0x20, 0x15, 0x35, 0x06
    ALLOW, DENY = 0x7FFF0000, 0x00050000 | 1          # SECCOMP_RET_ERRNO | EPERM
    # layout: ld arch, jne->deny, ld nr, jge x32->deny, jeq...->deny, jeq utimensat, ja, ret allow, utimensat args1 checks, ret deny
    n_eq = len(DENY_PATH_SYSCALLS)
    i_allow = 4 + n_eq + 2          # after the utimensat test
    i_ut = i_allow + 1
    i_deny = i_ut + 5
    out = [(LD, 0, 0, 4), (JEQ, 0, i_deny - 2, AUDIT_ARCH_X86_64), (LD, 0, 0, 0), (JGE, i_deny - 4, 0, 0x40000000)]
    for k, nr in enumerate(sorted(DENY_PATH_SYSCALLS)):
        idx = 4 + k
        out.append((JEQ, i_deny - idx - 1, 0, nr))
    idx = 4 + n_eq
    out.append((JEQ, i_ut - idx - 1, 0, NR_UTIMENSAT))
    out.append((0x05, 0, 0, 0))     # BPF_JA +0 (fall through to allow)
    out.append((RET, 0, 0, ALLOW))  # i_allow
    out += [(LD, 0, 0, 24), (JEQ, 0, i_deny - (i_ut + 1) - 1, 0), (LD, 0, 0, 28), (JEQ, 0, i_deny - (i_ut + 3) - 1, 0), (RET, 0, 0, ALLOW)]
    out.append((RET, 0, 0, DENY))   # i_deny
    assert len(out) == i_deny + 1, (len(out), i_deny)
    return out


def install_seccomp(libc):
    ins = seccomp_program()
    arr = (SockFilter * len(ins))(*[SockFilter(*x) for x in ins])
    fprog = SockFprog(len(ins), arr)
    if libc.prctl(22, 2, ctypes.byref(fprog), 0, 0) != 0:     # PR_SET_SECCOMP, SECCOMP_MODE_FILTER
        raise SystemExit(f"landlock_exec: seccomp failed errno {ctypes.get_errno()}")


def handled_for_abi(abi):
    h = 0
    for k, v in F.items():
        if k == "REFER" and abi < 2: continue
        if k == "TRUNCATE" and abi < 3: continue
        if k == "IOCTL_DEV" and abi < 5: continue
        h |= v
    return h


def main(argv):
    ro, rw, rwn, i = [], [], [], 0
    while i < len(argv) and argv[i] != "--":
        if argv[i] == "--ro": ro.append(argv[i + 1]); i += 2
        elif argv[i] == "--rw": rw.append(argv[i + 1]); i += 2
        elif argv[i] == "--rwn": rwn.append(argv[i + 1]); i += 2
        else: raise SystemExit(f"landlock_exec: unknown option {argv[i]}")
    cmd = argv[i + 1:]
    if not cmd:
        raise SystemExit("landlock_exec: no command")
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(SYS_CREATE, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    if abi < 1:
        raise SystemExit("landlock_exec: Landlock not available - refusing to run unsandboxed")
    handled = handled_for_abi(abi)
    attr = RulesetAttr(handled, 0, (SCOPE_ABSTRACT_UNIX | SCOPE_SIGNAL) if abi >= 6 else 0)
    size = ctypes.sizeof(RulesetAttr) if abi >= 6 else 16
    rfd = libc.syscall(SYS_CREATE, ctypes.byref(attr), ctypes.c_size_t(size), ctypes.c_uint32(0))
    if rfd < 0:
        raise SystemExit(f"landlock_exec: create_ruleset failed errno {ctypes.get_errno()}")
    ro_acc = F["EXECUTE"] | F["READ_FILE"] | F["READ_DIR"]
    for paths, acc in ((ro, ro_acc), (rw, handled), (rwn, handled & ~F["EXECUTE"])):
        for p in paths:
            if not os.path.exists(p):
                continue
            fd = os.open(p, os.O_PATH | os.O_CLOEXEC)
            a = acc & FILE_ONLY if not os.path.isdir(p) else acc
            if p.startswith("/dev"):
                a |= (F["IOCTL_DEV"] & handled) & (FILE_ONLY if not os.path.isdir(p) else ~0)
            pb = PathBeneath(a & handled, fd)
            if libc.syscall(SYS_ADD_RULE, ctypes.c_int(rfd), ctypes.c_int(RULE_PATH_BENEATH), ctypes.byref(pb), ctypes.c_uint32(0)) != 0:
                raise SystemExit(f"landlock_exec: add_rule {p} failed errno {ctypes.get_errno()}")
            os.close(fd)
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise SystemExit("landlock_exec: no_new_privs failed")
    if libc.syscall(SYS_RESTRICT, ctypes.c_int(rfd), ctypes.c_uint32(0)) != 0:
        raise SystemExit(f"landlock_exec: restrict_self failed errno {ctypes.get_errno()}")
    os.close(rfd)
    install_seccomp(libc)
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main(sys.argv[1:])
